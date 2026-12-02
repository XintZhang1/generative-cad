"""Re-import a delivered KCS block, its individual STEP parts and all cutting DXFs."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from math import dist, isclose
from pathlib import Path

import cadquery as cq
import ezdxf
from ezdxf import bbox as dxf_bbox
import numpy as np
import shapely
from scipy.spatial import cKDTree
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.gp import gp_Pnt2d
from OCP.TopAbs import TopAbs_IN
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TColStd import TColStd_SequenceOfAsciiString

from naval_acceptance import actual_cylinder
from naval_piping import audit_piping


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def step_reader(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("STEP reader rejected " + path.name)
    length = TColStd_SequenceOfAsciiString()
    reader.FileUnits(
        length, TColStd_SequenceOfAsciiString(), TColStd_SequenceOfAsciiString()
    )
    units = {length.Value(i + 1).ToCString().lower() for i in range(length.Length())}
    if units != {"millimetre"}:
        raise ValueError(f"Expected millimetre model units, found {sorted(units)}")
    return reader


def read_shape(path):
    r = step_reader(path)
    if not r.TransferRoots():
        raise ValueError("No readable STEP roots")
    return cq.Shape.cast(r.OneShape())


def extents(shape):
    b = shape.BoundingBox()
    return np.array((b.xmin, b.ymin, b.zmin, b.xmax, b.ymax, b.zmax))


def signatures(shape):
    solids = shape.Solids()
    return {
        "faces": len(shape.Faces()),
        "solids": len(solids),
        "volume_mm3": sum(s.Volume() for s in solids),
        "bounds_mm": extents(shape).tolist(),
    }


def same_counts_and_bounds(a, b):
    return (
        a["faces"] == b["faces"]
        and a["solids"] == b["solids"]
        and isclose(a["volume_mm3"], b["volume_mm3"], rel_tol=2e-5, abs_tol=0.1)
        and max(abs(np.asarray(a["bounds_mm"]) - b["bounds_mm"])) < 0.1
    )


def surface_witnesses(shape):
    """World-space probes on each trimmed face and its edges, retaining their type."""
    edges, faces = shape.Edges(), shape.Faces()
    boundary = [p.toTuple() for edge in edges for p in edge.sample(9)[0]]
    interior = []
    for face in faces:
        u0, u1, v0, v1 = face.uvBounds()
        for fu in (0.21, 0.5, 0.79):
            for fv in (0.21, 0.5, 0.79):
                u, v = u0 + fu * (u1 - u0), v0 + fv * (v1 - v0)
                if (
                    BRepClass_FaceClassifier(face.wrapped, gp_Pnt2d(u, v), 1e-7).State()
                    == TopAbs_IN
                ):
                    interior.append(face.positionAt(u, v).toTuple())
    return [
        (boundary, cq.Compound.makeCompound(edges)),
        (interior, cq.Compound.makeCompound(faces)),
    ]


def world_deviation(reference, actual, tolerance=0.10):
    """Compare both directions. Differing STEP parameterizations use trimmed B-rep distance."""
    maximum = 0.0
    count = 0
    for left, right in zip(reference, actual):
        for (points, _), (other_points, target) in ((left, right), (right, left)):
            if not points:
                continue
            count += len(points)
            distances = (
                cKDTree(other_points).query(points)[0]
                if other_points
                else np.full(len(points), np.inf)
            )
            for i in np.flatnonzero(distances > tolerance):
                distances[i] = target.distance(cq.Vertex.makeVertex(*points[i]))
                if distances[i] > tolerance:
                    return {
                        "passed": False,
                        "probes": count,
                        "witness_error_mm": float(distances[i]),
                    }
            maximum = max(maximum, float(np.max(distances)))
    return {"passed": bool(count), "probes": count, "max_error_bound_mm": maximum}


CHORD_MM = 0.025
DRAWING_TOLERANCE_MM = 0.25


def dxf_paths(entities):
    paths = []
    for e in entities:
        kind = e.dxftype()
        if kind == "LINE":
            points = [e.dxf.start, e.dxf.end]
        elif kind in {"ARC", "CIRCLE", "SPLINE", "ELLIPSE"}:
            points = list(e.flattening(CHORD_MM))
        elif kind in {"LWPOLYLINE", "POLYLINE"}:
            paths.extend(dxf_paths(e.virtual_entities()))
            continue
        else:
            raise ValueError("Unsupported cut geometry " + kind)
        if len(points) < 2 or max(abs(p.z) for p in points) > DRAWING_TOLERANCE_MM:
            raise ValueError("Non-planar or empty DXF edge")
        paths.append(np.asarray([(p.x, p.y) for p in points]))
    return paths


def cut_paths(wires, transverse):
    paths = []
    for wire in wires:
        for edge in wire.Edges():
            pts = edge.sample(CHORD_MM)[0]
            if edge.IsClosed():
                pts = [*pts, pts[0]]
            paths.append(
                np.asarray([(p.y, p.z) if transverse else (p.x, p.y) for p in pts])
            )
    return paths


def closed_profile(paths):
    if not paths:
        raise ValueError("Empty cutting profile")
    ends = np.vstack([(p[0], p[-1]) for p in paths])
    tree = cKDTree(ends)
    if any(len(group) != 2 for group in tree.query_ball_point(ends, 0.10)):
        raise ValueError("Cut paths contain an open or branched endpoint")
    segments = np.vstack([np.stack((p[:-1], p[1:]), axis=1) for p in paths])
    edges = shapely.linestrings(segments)
    length = float(np.sum(shapely.length(edges)))
    # Sample long straight spans as well as all curved-span chord endpoints.
    points = shapely.get_coordinates(shapely.segmentize(edges, 20.0))
    return shapely.STRtree(edges), shapely.points(points), length


def profile_match(wires, entities, transverse):
    native = closed_profile(cut_paths(wires, transverse))
    drawing = closed_profile(dxf_paths(entities))
    errors = []
    for src, dst in ((native, drawing), (drawing, native)):
        _, gaps = dst[0].query_nearest(src[1], return_distance=True, all_matches=False)
        errors.append(float(max(gaps)))
    length_error = abs(native[2] - drawing[2])
    return {
        "passed": max(errors) <= DRAWING_TOLERANCE_MM
        and length_error <= max(0.5, native[2] * 5e-5),
        "step_to_drawing_mm": errors[0],
        "drawing_to_step_mm": errors[1],
        "cut_length_delta_mm": length_error,
        "tolerance_mm": DRAWING_TOLERANCE_MM,
    }


def covers_circle(entities, center, radius):
    intervals = []
    for edge in entities:
        if edge.dxftype() not in ("CIRCLE", "ARC"):
            continue
        c = edge.ocs().to_wcs(edge.dxf.center)
        if dist((c.x, c.y), center) > 0.15 or abs(edge.dxf.radius - radius) > 0.1:
            continue
        if edge.dxftype() == "CIRCLE":
            return True
        start, end = edge.dxf.start_angle % 360, edge.dxf.end_angle % 360
        if edge.dxf.extrusion.z < 0:
            start, end = (180 - end) % 360, (180 - start) % 360
        intervals.extend([(start, end)] if end >= start else [(start, 360), (0, end)])
    end = 0.0
    for a, b in sorted(intervals):
        if a > end + 1e-3:
            return False
        end = max(end, b)
    return end >= 359.999


def audit_exchange(directory):
    root = Path(directory)
    checks = {}

    def check(name, ok, value):
        checks[name] = {"passed": bool(ok), "observed": value}

    def guard(name, fn):
        try:
            fn()
        except Exception as exc:
            check(
                name,
                False,
                {
                    "error": type(exc).__name__,
                    "message": str(exc).replace(str(root), "."),
                },
            )

    def run():
        manifest = rows(root / "parts.csv")
        plates = rows(root / "plate-register.csv")
        holes = rows(root / "penetrations.csv")
        nets = json.loads((root / "pipe-networks.json").read_bytes())
        bindings = json.loads((root / "local_input.json").read_bytes())["bindings"]
        expected = sorted(v for k, v in bindings.items() if k.startswith("station_"))
        names = [r["id"] for r in manifest]
        check(
            "manufactured_piece_marks",
            bool(names) and len(set(names)) == len(names),
            {"pieces": len(names), "kinds": dict(Counter(r["kind"] for r in manifest))},
        )
        frame_rows = [r for r in plates if r["kind"] == "frame"]
        division_rows = [r for r in plates if r["kind"] == "bulkhead"]
        check(
            "six_frames_and_division",
            len(expected) == 6
            and len(frame_rows) == 6
            and len(division_rows) == 1
            and np.allclose(
                sorted(float(r["station_m"]) for r in frame_rows),
                expected,
                atol=1e-6,
                rtol=0,
            )
            and abs(float(division_rows[0]["station_m"]) - bindings["divider_station"])
            < 1e-6,
            {"expected_stations_m": expected, "divider_m": bindings["divider_station"]},
        )
        ref = {r["id"]: r for r in manifest}
        parent_tag = "KCS_parent_surface"
        part_shapes, part_signatures = {}, {}
        for tag in names + [parent_tag]:

            def inspect_part():
                if Path(tag).name != tag:
                    raise ValueError("Invalid piece mark")
                obj = read_shape(root / "parts" / tag / "part.step")
                sig = signatures(obj)
                surface = tag == parent_tag or ref[tag]["kind"] == "surface"
                if tag == parent_tag:
                    want_volume = 0
                    wanted_faces = sig["faces"]
                else:
                    r = ref[tag]
                    want_volume = float(r["solid_volume_m3"] or 0) * 1e9
                    wanted_faces = int(r["brep_faces"])
                part_shapes[tag], part_signatures[tag] = obj, sig
                ok = (
                    obj.isValid()
                    and sig["faces"] == wanted_faces
                    and sig["faces"] > 0
                    and (
                        sig["solids"] == 0
                        if surface
                        else sig["solids"] >= 1
                        and want_volume > 0
                        and isclose(
                            sig["volume_mm3"], want_volume, rel_tol=5e-5, abs_tol=0.15
                        )
                    )
                )
                check("step_part." + tag, ok, {"expected_faces": wanted_faces, **sig})

            guard("step_part." + tag, inspect_part)
        systems = {p["system"] for p in nets}
        check("pipe_media", systems == {"ballast", "service_water"}, sorted(systems))
        holes_by_host = defaultdict(list)
        for row in holes:
            holes_by_host[row["host"]].append(row)
        for row in frame_rows + division_rows:
            hh = holes_by_host[row["mark"]]
            check(
                "two_drawing_passages." + row["mark"],
                len(hh) == 2 and {r["system"] for r in hh} == systems,
                [r["id"] for r in hh],
            )
        for row in plates:
            tag = row["mark"]

            def inspect_drawing():
                path = root / "drawings" / (tag + ".dxf")
                doc = ezdxf.readfile(path)
                if doc.units != 4:
                    raise ValueError("DXF $INSUNITS is not millimetres")
                entities = list(doc.modelspace())
                if not entities:
                    raise ValueError("Empty modelspace")
                bounds = dxf_bbox.extents(entities, fast=False)
                xy = [
                    bounds.extmin.x,
                    bounds.extmin.y,
                    bounds.extmax.x,
                    bounds.extmax.y,
                ]
                step_box = part_signatures[tag]["bounds_mm"]
                transverse = row["kind"] in ("frame", "bulkhead")
                projected = [
                    step_box[i] for i in ((1, 2, 4, 5) if transverse else (0, 1, 3, 4))
                ]
                bbox_delta = float(np.max(np.abs(np.array(xy) - projected)))
                if transverse:
                    station = float(row["station_m"])
                    plane = cq.Plane((station * 1000, 0, 0), (0, 1, 0), (1, 0, 0))
                else:
                    elevation = (step_box[2] + step_box[5]) / 2
                    plane = cq.Plane((0, 0, elevation), (1, 0, 0), (0, 0, 1))
                section = (
                    cq.Workplane(plane).newObject([part_shapes[tag]]).section().val()
                )
                wires = section.Wires()
                contour = profile_match(wires, entities, transverse)
                ok = bbox_delta < 0.5 and contour["passed"]
                found = []
                if transverse:
                    station = (step_box[0] + step_box[3]) / 2000
                    ok = ok and abs(station - float(row["station_m"])) < 0.00015
                    for hole in holes_by_host[tag]:
                        center = np.asarray(json.loads(hole["center_m"])) * 1000
                        radius = float(hole["hole_diameter_m"]) * 500
                        steel = actual_cylinder(part_shapes[tag], center, radius)
                        dxf_hole = covers_circle(entities, center[1:], radius)
                        valid = bool(
                            steel
                            and abs(steel[1] - radius) < 0.1
                            and steel[2] < 0.15
                            and abs(steel[3] - float(row["thickness_mm"])) < 0.1
                            and dxf_hole
                        )
                        found.append(
                            {
                                "id": hole["id"],
                                "center_yz_mm": center[1:].tolist(),
                                "through_radius_mm": steel[1] if steel else None,
                                "plate_thickness_mm": steel[3] if steel else None,
                                "dxf_closed_hole": dxf_hole,
                                "passed": valid,
                            }
                        )
                        ok = ok and valid
                check(
                    "dxf." + tag,
                    ok,
                    {
                        "units": "mm",
                        "entities": len(entities),
                        "bounds_delta_mm": bbox_delta,
                        "cut_profile": contour,
                        "holes": found,
                    },
                )
                if row["kind"] == "frame":
                    mold = ezdxf.readfile(root / "templates" / (tag + ".dxf"))
                    ext = dxf_bbox.extents(mold.modelspace(), fast=False)
                    mold_ext = [ext.extmin.x, ext.extmin.y, ext.extmax.x, ext.extmax.y]
                    gap = float(np.max(np.abs(np.asarray(mold_ext) - xy)))
                    outer = max(wires, key=lambda w: cq.Face.makeFromWires(w).Area())
                    profile = profile_match([outer], mold.modelspace(), True)
                    check(
                        "frame_template." + tag,
                        mold.units == 4 and gap < 0.5 and profile["passed"],
                        {
                            "bounds_delta_mm": gap,
                            "shell_outline": profile,
                            "entities": len(mold.modelspace()),
                        },
                    )

            guard("dxf." + tag, inspect_drawing)
        for plan in nets:
            name = plan["system"]

            def inspect_network():
                tags = [r["id"] for r in plan["items"] + plan["supports"]]
                solids = {k: part_shapes[k] for k in tags}
                hosts = {
                    r["id"]: part_shapes[r["host"]]
                    for r in holes
                    if r["system"] == name
                }
                measured = audit_piping(plan, solids, frame_shapes=hosts)
                check(
                    "step_pipe_network." + name,
                    measured["passed"],
                    {
                        "checks": len(measured["checks"]),
                        "failed": {
                            k: v
                            for k, v in measured["checks"].items()
                            if not v["passed"]
                        },
                    },
                )

            guard("step_pipe_network." + name, inspect_network)
        patch = [r["id"] for r in manifest if r["kind"] == "surface"]
        check("source_surface_inventory", len(patch) == 1, patch)
        assys = {
            "block-assembly.step": set(names),
            "general-arrangement.step": (set(names) - set(patch)) | {parent_tag},
            "pipe-gallery.step": {
                r["id"] for r in manifest if r["group"] in ("piping", "outfit")
            },
        }
        reference_probes = {}
        for filename, wanted in assys.items():

            def inspect_assembly():
                path = root / filename
                step_reader(path)
                tree = cq.Assembly.load(str(path))
                actual = {node.name: node for node in tree.children}
                valves = {}
                mismatched = []
                placements = {}
                for tag in sorted(wanted & actual.keys()):
                    component = actual[tag].toCompound()
                    equal = tag in part_signatures and same_counts_and_bounds(
                        signatures(component), part_signatures[tag]
                    )
                    if equal:
                        if tag not in reference_probes:
                            reference_probes[tag] = surface_witnesses(part_shapes[tag])
                        placements[tag] = world_deviation(
                            reference_probes[tag], surface_witnesses(component)
                        )
                    if not equal or not placements[tag]["passed"]:
                        mismatched.append(tag)
                    if ref.get(tag, {}).get("kind") == "valve":
                        valves[tag] = {
                            "valid_world_brep": component.isValid(),
                            "center_mm": list(component.Center().toTuple()),
                            "world_surface_and_edge_fit": placements.get(
                                tag, {"passed": False}
                            ),
                        }
                check(
                    "step_assembly." + filename,
                    set(actual) == wanted
                    and not mismatched
                    and len(valves) == len(nets)
                    and all(v["valid_world_brep"] for v in valves.values())
                    and len(tree.children) == len(actual),
                    {
                        "expected_occurrences": len(wanted),
                        "read_occurrences": len(tree.children),
                        "missing": sorted(wanted - set(actual)),
                        "unexpected": sorted(set(actual) - wanted),
                        "shape_or_placement_changes": mismatched,
                        "world_space_comparisons": placements,
                        "loaded_valves": valves,
                    },
                )

            guard("step_assembly." + filename, inspect_assembly)

    guard("delivery_manifest", run)
    return {
        "passed": bool(checks) and all(r["passed"] for r in checks.values()),
        "check_count": len(checks),
        "failed_checks": [k for k, v in checks.items() if not v["passed"]],
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = audit_exchange(args.directory)
    path = args.directory / "exchange-audit.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(
        f"{report['check_count']} checks; {len(report['failed_checks'])} failed",
        report["failed_checks"],
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
