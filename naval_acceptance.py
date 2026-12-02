"""Inspect the source KCS and the structural/pipe solids in full-scale ship coordinates.

No nominal section template is used for hull fit: transverse rays intersect the
actual source faces, then the steel at each measured intersection is queried.
"""

from collections import Counter
from itertools import combinations
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Cylinder, GeomAbs_Plane
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

from naval_piping import REFERENCE, VALVE, audit_piping


def native(shape):
    if hasattr(shape, "shape") and not isinstance(shape, cq.Shape):
        shape = shape.shape
    return shape if isinstance(shape, cq.Shape) else cq.Shape.cast(shape)


def metal_at(shape, point):
    return any(s.isInside(cq.Vector(*point), 0.001) for s in shape.Solids())


def hull_report(shape):
    size = shape.BoundingBox()
    types = Counter()
    degrees = []
    curved = 0
    for face in shape.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        types[face.geomType()] += 1
        if surface.GetType() != GeomAbs_BSplineSurface:
            continue
        degrees.append([surface.UDegree(), surface.VDegree()])
        # Inspect a patch of the evaluated surface, independent of its storage type.
        up = np.linspace(surface.FirstUParameter(), surface.LastUParameter(), 5)[1:-1]
        vp = np.linspace(surface.FirstVParameter(), surface.LastVParameter(), 5)[1:-1]
        xyz = np.asarray([surface.Value(u, v).Coord() for u in up for v in vp])
        singular = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
        curved += int(singular[-1] > 0.1)
    return {
        "faces": dict(types),
        "bspline_faces": len(degrees),
        "curved_bspline_faces": curved,
        "degrees": degrees,
        "envelope_m": [v / 1000 for v in (size.xlen, size.ylen, size.zlen)],
    }


def hull_fit(shell, frames):
    """Measure shell-fit at six elevations per station on both sides of the ship."""
    cutter = IntCurvesFace_ShapeIntersector()
    cutter.Load(shell.wrapped, 0.01)
    bound = shell.BoundingBox()
    result = {}
    for frame in frames:
        obj = native(frame["shape"])
        b = obj.BoundingBox()
        x = float(frame["station_m"]) * 1000
        data = []
        for fraction in (0.12, 0.26, 0.42, 0.57, 0.73, 0.88):
            z = b.zmin + fraction * b.zlen
            ray = gp_Lin(gp_Pnt(x, bound.ymin - 100, z), gp_Dir(0, 1, 0))
            cutter.Perform(ray, 0, bound.ylen + 200)
            if not cutter.IsDone() or cutter.NbPnt() < 2:
                continue
            ys = sorted(cutter.Pnt(i + 1).Y() for i in range(cutter.NbPnt()))
            if ys[-1] - ys[0] < 0.2 * bound.ylen:
                continue
            for y, sign in ((ys[0], -1), (ys[-1], 1)):
                p = (x, y, z)
                gap = obj.distance(cq.Vertex.makeVertex(*p))
                data.append(
                    {
                        "side": "port" if sign > 0 else "starboard",
                        "z_m": z / 1000,
                        "gap_mm": round(gap, 5),
                        "overshoots_2mm": metal_at(obj, (x, y + 2 * sign, z)),
                        "inboard_steel": metal_at(obj, (x, y - 2 * sign, z)),
                    }
                )
        result[frame["id"]] = {
            "sample_count": len(data),
            "max_gap_mm": max((s["gap_mm"] for s in data), default=None),
            "samples": data,
            "passed": len(data) >= 8
            and all(
                s["gap_mm"] < 1 and s["inboard_steel"] and not s["overshoots_2mm"]
                for s in data
            ),
        }
    return result


def plate_thickness(row):
    obj = native(row["shape"])
    axis = 0 if row["kind"] in ("frame", "bulkhead") else 2
    planes = []
    for f in obj.Faces():
        surface = BRepAdaptor_Surface(f.wrapped)
        if surface.GetType() == GeomAbs_Plane:
            plane = surface.Plane()
            if abs(plane.Axis().Direction().Coord()[axis]) > 0.999999:
                planes.append(plane.Location().Coord()[axis])
    if axis == 0 and "station_m" in row:
        datum = row["station_m"] * 1000
        lo = [v for v in planes if v < datum - 0.01]
        hi = [v for v in planes if v > datum + 0.01]
        return (min(hi) - max(lo)) if lo and hi else None
    return max(planes) - min(planes) if len(planes) >= 2 else None


def actual_cylinder(shape, center, expected_radius):
    """Find a cylindrical B-rep face on the specified full-scale transverse penetration."""
    choices = []
    for f in shape.Faces():
        s = BRepAdaptor_Surface(f.wrapped)
        if s.GetType() != GeomAbs_Cylinder:
            continue
        c = s.Cylinder()
        if abs(c.Axis().Direction().X()) < 0.999999:
            continue
        anchor = c.Location()
        eccentricity = np.hypot(anchor.Y() - center[1], anchor.Z() - center[2])
        bb = f.BoundingBox()
        if bb.xmin - 0.02 <= center[0] <= bb.xmax + 0.02 and eccentricity <= 1:
            choices.append(
                (abs(c.Radius() - expected_radius), c.Radius(), eccentricity, bb.xlen)
            )
    return min(choices) if choices else None


def bbox_gap(a, b):
    return np.linalg.norm(
        [
            max(a_min - b_max, b_min - a_max, 0)
            for a_min, b_max, b_min, a_max in (
                (a.xmin, b.xmax, b.xmin, a.xmax),
                (a.ymin, b.ymax, b.ymin, a.ymax),
                (a.zmin, b.zmax, b.zmin, a.zmax),
            )
        ]
    )


def circuit_gap(plan_a, plan_b, shapes):
    a = [i["id"] for i in plan_a["items"] + plan_a["supports"]]
    b = [i["id"] for i in plan_b["items"] + plan_b["supports"]]
    bounds = {k: shapes[k].BoundingBox() for k in a + b}
    pairs = sorted((bbox_gap(bounds[p], bounds[q]), p, q) for p in a for q in b)
    best = (float("inf"), None, None)
    for lower, p, q in pairs:
        if lower > best[0] + 0.01:
            break
        best = min(best, (shapes[p].distance(shapes[q]), p, q))
    return {"minimum_gap_mm": best[0], "closest": [best[1], best[2]]}


def audit_assembly(
    shell,
    structures,
    plan,
    pipe_shapes,
    *,
    expected_stations_m,
    expected_axis=None,
    block_x=(170.0, 186.0),
    deck_levels_m=(4.0, 13.8),
    stringer_levels_m=(6.4, 11.05),
    divider_station_m=180.4,
    reference=REFERENCE,
):
    """Return fail-closed geometric acceptance; shape values are native OCCT mm.

    structures: {id,kind,shape,material,thickness_m,station_m?} records.
    plan: one planning record or a list. Two distinct service lines are required
    by the KCS pilot brief. expected_axis, if supplied, is a source XYZ extent in m.
    """
    checks = {}

    def check(key, passed, observed):
        checks[key] = {"passed": bool(passed), "observed": observed}

    def guard(key, func):
        try:
            func()
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            AttributeError,
            OSError,
        ) as exc:
            check(key, False, {"error": type(exc).__name__, "message": str(exc)})

    shell = native(shell)
    structures = list(structures)
    plans = [plan] if isinstance(plan, dict) else list(plan)
    frames = [r for r in structures if r.get("kind") == "frame"]
    decks = [r for r in structures if r.get("kind") == "deck"]
    expected = sorted(expected_stations_m)

    def inspect_hull():
        h = hull_report(shell)
        extent = h["envelope_m"]
        # The reference is full scale. A model-scale or half-breadth shell is incomplete.
        scale_ok = 210 < extent[0] < 260 and 30 < extent[1] < 36 and 10 < extent[2] < 35
        if expected_axis is not None:
            scale_ok = scale_ok and np.allclose(
                extent, expected_axis, rtol=0.01, atol=0.01
            )
        check("source_brep", h["curved_bspline_faces"] >= 1 and scale_ok, h)

    guard("source_brep", inspect_hull)
    stations = sorted(r.get("station_m", -1e6) for r in frames)
    check(
        "transverse_stations",
        len(expected) >= 2
        and len(stations) == len(expected)
        and np.allclose(stations, expected, rtol=0, atol=0.0001),
        {"requested_m": expected, "delivered_m": stations},
    )

    def inspect_fit():
        fits = hull_fit(shell, frames)
        check(
            "frame_shell_fit",
            bool(fits) and all(f["passed"] for f in fits.values()),
            fits,
        )

    guard("frame_shell_fit", inspect_fit)
    panels = [
        r
        for r in structures
        if r.get("kind") in ("frame", "deck", "bulkhead", "longitudinal")
    ]
    check(
        "structure_roles",
        bool(frames)
        and bool(decks)
        and any(r.get("kind") == "longitudinal" for r in panels),
        dict(Counter(r.get("kind") for r in panels)),
    )
    for row in panels:

        def inspect_plate():
            obj = native(row["shape"])
            material = str(row.get("material", "")).lower()
            thickness = plate_thickness(row)
            required = float(row["thickness_m"]) * 1000
            steel = any(
                word in material
                for word in ("steel", "钢", "ah36", "dh36", "eh36", "s235", "s355")
            )
            check(
                "steel." + row["id"],
                obj.isValid()
                and obj.Volume() > 0
                and steel
                and required > 0
                and thickness is not None
                and abs(thickness - required) < 0.1,
                {
                    "declared_material": material,
                    "expected_plate_mm": required,
                    "measured_plate_mm": thickness,
                    "metal_volume_m3": obj.Volume() / 1e9,
                },
            )

        guard("steel." + row["id"], inspect_plate)

    def inspect_levels():
        extends = []
        for level in deck_levels_m:
            members = [
                native(row["shape"])
                for row in decks
                if abs(native(row["shape"]).BoundingBox().zmax / 1000 - level) < 0.0002
            ]
            if members:
                bounds = [m.BoundingBox() for m in members]
                extends.append(
                    [
                        min(b.xmin for b in bounds) / 1000,
                        max(b.xmax for b in bounds) / 1000,
                    ]
                )
        check(
            "working_deck_elevations",
            len(extends) == len(deck_levels_m)
            and all(np.allclose(r, block_x, atol=0.0002, rtol=0) for r in extends),
            {"levels_m": list(deck_levels_m), "actual_extents_m": extends},
        )
        positions = []
        for row in panels:
            if row["kind"] == "longitudinal":
                b = native(row["shape"]).BoundingBox()
                positions.append(
                    (
                        "port"
                        if b.ymin >= -1
                        else "starboard"
                        if b.ymax <= 1
                        else "both",
                        b.zmax / 1000,
                        b.xmin / 1000,
                        b.xmax / 1000,
                    )
                )
        obstructions = [
            native(r["shape"]).BoundingBox()
            for r in panels
            if r["kind"] in ("bulkhead", "frame")
        ]

        def full_run(side, level):
            cuts = sorted(
                (x0, x1)
                for s, z, x0, x1 in positions
                if s == side and abs(z - level) < 0.0002
            )
            if not cuts or abs(cuts[0][0] - block_x[0]) > 0.0002:
                return False
            end = cuts[0][1]
            for start, stop in cuts[1:]:
                if start > end + 0.0002 and not any(
                    b.xmin / 1000 - 0.0002 <= end < start <= b.xmax / 1000 + 0.0002
                    for b in obstructions
                ):
                    return False
                end = max(end, stop)
            return abs(end - block_x[1]) <= 0.0002

        check(
            "side_stringer_levels",
            all(
                full_run(side, z)
                for side in ("port", "starboard")
                for z in stringer_levels_m
            ),
            positions,
        )

    guard("working_surfaces", inspect_levels)
    dividers = [
        r
        for r in panels
        if r["kind"] == "bulkhead"
        and abs(r.get("station_m", -1e6) - divider_station_m) < 0.0002
    ]
    check(
        "internal_division",
        len(dividers) == 1,
        {
            "count": len(dividers),
            "station_m": divider_station_m,
            "role": "Non-watertight internal division",
        },
    )
    services = [p.get("system") for p in plans]
    sizes = [p.get("nominal_size") for p in plans]
    check(
        "independent_service_specifications",
        len(set(services)) >= 2 and set(sizes) >= {"DN80", "DN100"},
        {"services": services, "nominal_sizes": sizes},
    )
    all_tags = [c["id"] for line in plans for c in line["items"] + line["supports"]]
    check(
        "pipe_product_inventory",
        len(all_tags) == len(set(all_tags)) and set(all_tags) <= set(pipe_shapes),
        {
            "declared": len(all_tags),
            "missing": sorted(set(all_tags) - set(pipe_shapes)),
        },
    )
    measured_openings = []
    for line in plans:
        name = line["system"]

        def inspect_line():
            subset = {
                c["id"]: native(pipe_shapes[c["id"]])
                for c in line["items"] + line["supports"]
            }
            host = {}
            for opening in line["penetrations"]:
                candidates = [
                    r
                    for r in frames
                    if abs(r["station_m"] - opening["plane_x_m"]) < 0.0001
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        "Expected exactly one structural frame at " + opening["id"]
                    )
                host[opening["id"]] = native(candidates[0]["shape"])
            p = audit_piping(line, subset, frame_shapes=host)
            check("connectivity." + name, p["passed"], p)
            kinds = Counter(c["kind"] for c in line["items"])
            routable = [
                c
                for c in line["items"]
                if c["kind"] == "straight"
                and min(c["a_m"][0], c["b_m"][0])
                < divider_station_m
                < max(c["a_m"][0], c["b_m"][0])
            ]
            if len(dividers) == 1 and len(routable) == 1:
                fit = routable[0]
                a, b = np.asarray(fit["a_m"]), np.asarray(fit["b_m"])
                ctr = 1000 * (a + (b - a) * (divider_station_m - a[0]) / (b[0] - a[0]))
                from naval_piping import PIPE

                rp = 500 * PIPE[fit["dn"]][0]
                rh = rp + 500 * line["diametral_clearance_m"]
                steel = native(dividers[0]["shape"])
                hole = actual_cylinder(steel, ctr, rh)
                interference = steel.intersect(subset[fit["id"]]).Volume()
                ring = sum(
                    metal_at(
                        steel, ctr + (rh + 2) * np.array((0, np.cos(v), np.sin(v)))
                    )
                    for v in np.arange(8) * np.pi / 4
                )
                check(
                    "division_passage." + name,
                    hole is not None
                    and abs(hole[1] - rh) < 0.2
                    and ring == 8
                    and interference < 1,
                    {
                        "bore_mm": 2 * hole[1] if hole else None,
                        "expected_bore_mm": 2 * rh,
                        "rim_samples": ring,
                        "overlap_mm3": interference,
                    },
                )
            else:
                check(
                    "division_passage." + name,
                    False,
                    {
                        "division_count": len(dividers),
                        "straight_crossings": len(routable),
                    },
                )
            check(
                "equipment." + name,
                len(line["supports"]) > 0
                and kinds["elbow"] > 0
                and (
                    not line["valve_station"]
                    or (kinds["valve"] == 1 and kinds["flange"] >= 2)
                )
                and (line["nominal_size"] != "DN100" or kinds["reducer"] > 0),
                dict(kinds),
            )
            for item in line["items"]:
                if item["kind"] == "valve":
                    original = cq.importers.importStep(
                        str(Path(reference) / VALVE)
                    ).val()
                    delivered = subset[item["id"]]
                    ratio = delivered.Volume() / original.Volume()
                    check(
                        "factory_valve." + item["id"],
                        abs(ratio - 1) < 1e-5
                        and len(delivered.Faces()) == len(original.Faces()),
                        {
                            "faces": len(delivered.Faces()),
                            "source_faces": len(original.Faces()),
                            "volume_ratio": ratio,
                        },
                    )
            for support in line["supports"]:
                foot = subset[support["id"]]
                x, y, _ = np.asarray(support["center_m"]) * 1000
                z = support["deck_z_m"] * 1000
                landed = any(
                    all(
                        metal_at(native(d["shape"]), (x + dx, y + dy, z - 0.25))
                        for dx in (-30, 30)
                        for dy in (-50, 50)
                    )
                    and foot.distance(native(d["shape"])) < 0.05
                    for d in decks
                )
                check(
                    "foot_on_platform." + support["id"],
                    landed,
                    {"deck_z_m": z / 1000, "four_foot_corners_in_steel": landed},
                )
            for opening in line["penetrations"]:
                center = np.asarray(opening["center_m"]) * 1000
                rh, rp = opening["hole_diameter_m"] * 500, opening["pipe_od_m"] * 500
                wall = actual_cylinder(host[opening["id"]], center, rh)
                pipe = actual_cylinder(subset[opening["pipe"]], center, rp)
                clearance = (
                    (wall[1] - pipe[1] - wall[2] - pipe[2]) if wall and pipe else None
                )
                check(
                    "physical_clearance." + opening["id"],
                    wall
                    and pipe
                    and abs(wall[1] - rh) < 0.2
                    and abs(pipe[1] - rp) < 0.2
                    and abs(clearance - (rh - rp)) < 0.5,
                    {
                        "radial_clearance_mm": clearance,
                        "nominal_radial_mm": rh - rp,
                        "measured_web_mm": wall[3] if wall else None,
                    },
                )
                if wall:
                    measured_openings.append((opening["id"], center, wall[1]))

        guard("line." + name, inspect_line)
    for a, b in combinations(plans, 2):

        def inspect_gap():
            report = circuit_gap(a, b, pipe_shapes)
            check(
                "service_separation." + a["system"] + "." + b["system"],
                report["minimum_gap_mm"] > 0.1,
                report,
            )

        guard("service_separation", inspect_gap)
    ligaments = []
    for (a, p, r), (b, q, s) in combinations(measured_openings, 2):
        if abs(p[0] - q[0]) < 0.1:
            ligaments.append(
                {
                    "openings": [a, b],
                    "edge_to_edge_mm": float(np.linalg.norm(p[1:] - q[1:]) - r - s),
                }
            )
    check(
        "cross_service_frame_ligaments",
        len(ligaments) >= len(expected)
        and all(v["edge_to_edge_mm"] > 0 for v in ligaments),
        ligaments,
    )
    return {
        "passed": bool(checks) and all(v["passed"] for v in checks.values()),
        "checks": checks,
        "scope": "Native CAD geometry and declared steel specification; no material certification or hydraulic rating.",
    }
