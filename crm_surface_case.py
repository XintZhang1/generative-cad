"""Replay symbol-only study ribs cut directly from the NASA CRM-HL reference STEP."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
import shutil

import cadquery as cq
from OCP.STEPControl import STEPControl_Reader
from OCP.TColStd import TColStd_SequenceOfAsciiString

from engineering_views import (
    build_views,
    mesh_mappers,
    native_image,
    records,
    bounds,
    sheet,
)
from surface_reference import exact_section, inspect_reference, read_reference


REFERENCE = "https://commonresearchmodel.larc.nasa.gov/high-lift-crm/high-lift-crm-geometry/reference-geometry/"
URL = "https://commonresearchmodel.larc.nasa.gov/wp-content/uploads/sites/7/2023/02/wing01.stp.zip"
STEP_SHA = "40577f252522a9e58b65f6678521313bc891547266a6cc75a4537cfa42e96d87"
ARCHIVE_SHA = "0d212c0fffe1a1992829893d24fa58b9567854e0ef20731b52c8aa804bee79fb"
FRACTIONS = {
    "one_eighth": 1 / 8,
    "one_fifth": 1 / 5,
    "one_quarter": 1 / 4,
    "one_third": 1 / 3,
    "two_fifths": 2 / 5,
    "one_half": 1 / 2,
    "three_fifths": 3 / 5,
    "two_thirds": 2 / 3,
    "three_quarters": 3 / 4,
    "four_fifths": 4 / 5,
    "seven_eighths": 7 / 8,
}


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def local_rib_face(section, x0, x1):
    """Keep two original skin chains; close only at the two selected chord planes."""
    b = section.BoundingBox()
    slab = cq.Solid.makeBox(
        x1 - x0, b.ylen + 2.0, b.zlen + 2.0, (x0, b.ymin - 1.0, b.zmin - 1.0)
    )
    inside = [edge for e in section.Edges() for edge in e.intersect(slab).Edges()]
    chains = cq.Wire.combine(inside, tol=0.01)
    if len(chains) != 2:
        raise ValueError(
            f"Expected exactly two native skin chains between chord limits, found {len(chains)}."
        )
    ends = [sorted((w.startPoint(), w.endPoint()), key=lambda p: p.x) for w in chains]
    closures = []
    for i, target in enumerate((x0, x1)):
        a, c = ends[0][i], ends[1][i]
        if max(abs(a.x - target), abs(c.x - target)) > 0.01:
            raise ValueError(
                "Skin chains do not terminate on the requested rib planes."
            )
        closures.append(cq.Edge.makeLine(a, c))
    loop = cq.Wire.assembleEdges([*inside, *closures])
    face = cq.Face.makeFromWires(loop)
    if not loop.IsClosed() or not face.isValid():
        raise ValueError("Invalid skin-bounded wing web.")
    return face


def dxf(curves, station, path):
    frame = cq.Plane((0, station, 0), (1, 0, 0), (0, -1, 0))
    cq.exporters.exportDXF(cq.Workplane(frame).newObject([curves]), str(path))


def build(source, proposal_path, out, *, gauge_m=0.012):
    source, proposal_path, out = map(Path, (source, proposal_path, out))
    if not 0 < gauge_m < 1:
        raise ValueError(
            "Supply a positive, metre-based drawing gauge below one metre."
        )
    program = json.loads(proposal_path.read_bytes())
    wing = read_reference(source)
    source_info = inspect_reference(source, wing)
    if source_info["sha256"] != STEP_SHA:
        raise ValueError("This case requires the original NASA CRM-HL WING01.")
    reader = STEPControl_Reader()
    reader.ReadFile(str(source))
    length, angle, solid = [TColStd_SequenceOfAsciiString() for _ in range(3)]
    reader.FileUnits(length, angle, solid)
    units = [length.Value(i).ToCString() for i in range(1, length.Length() + 1)]
    out.mkdir(parents=True, exist_ok=True)
    contours = out / "sections"
    contours.mkdir(exist_ok=True)
    parts = out / "parts"
    (parts / "reference_wing").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, parts / "reference_wing" / "part.step")
    obj, active, station_ids = {}, {}, set()
    b = source_info["bounds_m"]
    if not isinstance(program, dict) or set(program) != {"steps"}:
        raise ValueError("Expect one ordered steps array.")
    for step in program["steps"]:
        code, name, *args = step
        if not re.fullmatch("[A-Za-z_][A-Za-z_0-9]*", name) or name in obj:
            raise ValueError("Invalid or repeated feature identifier.")
        if code == "SECTION":
            (span,) = args
            if span in station_ids:
                raise ValueError("Repeated span station.")
            station_ids.add(span)
            y = b["ymin"] + (b["ymax"] - b["ymin"]) * FRACTIONS[span]
            curve = exact_section(wing, "Y", y)
            chains = cq.Wire.combine(curve.Edges(), tol=0.01)
            skin = max(chains, key=lambda w: w.BoundingBox().xlen)
            box = skin.BoundingBox()
            cq.exporters.export(curve, str(contours / f"{name}.step"))
            dxf(curve, y * 1000, contours / f"{name}.dxf")
            obj[name] = dict(
                curve=skin,
                section=name,
                y=y,
                x=box.xmin,
                chord=box.xlen,
                span=span,
                edges=len(curve.Edges()),
                holes=[],
            )
        elif code == "RIB":
            parent, front, rear = args
            data = obj[parent]
            if data["section"] != parent or parent in active:
                raise ValueError("Each rib requires its own station.")
            if not 0 < FRACTIONS[front] < FRACTIONS[rear] < 1:
                raise ValueError("Invalid chord interval.")
            lo, hi = [data["x"] + FRACTIONS[k] * data["chord"] for k in (front, rear)]
            face = local_rib_face(data["curve"], lo, hi)
            obj[name] = {
                **data,
                "face": face,
                "web": name,
                "front_fraction": front,
                "rear_fraction": rear,
            }
            active[parent] = name
        elif code == "BORE":
            parent, position, size = args
            data = obj[parent]
            if active.get(data["section"]) != parent:
                raise ValueError("Each bore must extend its current web.")
            x = data["x"] + FRACTIONS[position] * data["chord"]
            intersection = exact_section(data["face"], "X", x / 1000)
            if len(intersection.Edges()) != 1:
                raise ValueError("Bore overlaps a preceding cut or misses the web.")
            at = intersection.BoundingBox()
            z = (at.zmin + at.zmax) / 2
            r = at.zlen * FRACTIONS[size] / 2
            p = (x, data["y"] * 1000, z)
            circle = cq.Face.makeFromWires(
                cq.Wire.makeCircle(r, cq.Vector(*p), cq.Vector(0, 1, 0))
            )
            result = data["face"].cut(circle).Faces()
            if (
                len(result) != 1
                or not result[0].isValid()
                or not isclose(
                    data["face"].Area() - result[0].Area(), circle.Area(), rel_tol=1e-6
                )
            ):
                raise ValueError("Bore lacks a full material rim.")
            obj[name] = {
                **data,
                "face": result[0],
                "holes": [
                    *data["holes"],
                    {
                        "id": name,
                        "center_m": [v / 1000 for v in p],
                        "diameter_m": r / 500,
                    },
                ],
            }
            active[data["section"]] = name
        else:
            raise ValueError(f"Unknown operation {code}")
    if len(active) < 3 or len(active) != len(station_ids):
        raise ValueError("Construct at least three independent rib stations.")
    objects = [wing]
    design = {
        "title": "NASA CRM-HL 研究机翼",
        "parts": [{"id": "reference_wing"}],
        "instances": [
            {
                "id": "skin",
                "part": "reference_wing",
                "group": "reference_skin",
                "translation_m": [0, 0, 0],
            }
        ],
        "groups": {
            "reference_skin": {"name_zh": "NASA 参考翼面"},
            "webs": {"name_zh": "概念翼肋"},
        },
    }
    measured = []
    for final in active.values():
        data = obj[final]
        face = data["face"]
        name = data["web"]
        if len(data["holes"]) < 2:
            raise ValueError("Wing web needs distinct machining operations.")
        solid = cq.Solid.extrudeLinear(
            face.outerWire(), face.innerWires(), (0, gauge_m * 1000, 0)
        ).translate((0, -gauge_m * 500, 0))
        if not solid.isValid() or solid.Volume() <= 0:
            raise ValueError("Invalid rib solid.")
        folder = parts / name
        folder.mkdir(exist_ok=True)
        cq.exporters.export(solid, str(folder / "part.step"))
        dxf(face, data["y"] * 1000, folder / "web.dxf")
        restored = read_reference(folder / "part.step")
        if (
            len(restored.Solids()) != 1
            or not restored.isValid()
            or not isclose(restored.Volume(), solid.Volume(), rel_tol=1e-6)
        ):
            raise ValueError("Rib failed STEP roundtrip.")
        objects.append(solid)
        design["parts"].append({"id": name})
        design["instances"].append(
            {"id": name, "part": name, "group": "webs", "translation_m": [0, 0, 0]}
        )
        measured.append(
            {
                "rib": name,
                "station": data["section"],
                "span_fraction": data["span"],
                "y_m": data["y"],
                "native_section_edges": data["edges"],
                "full_chord_m": data["chord"] / 1000,
                "gauge_m": gauge_m,
                "front": data["front_fraction"],
                "rear": data["rear_fraction"],
                "holes": data["holes"],
                "volume_m3": solid.Volume() / 1e9,
            }
        )
    cq.exporters.export(
        cq.Compound.makeCompound(objects), str(out / "wing-with-study-ribs.step")
    )
    save(out / "design.json", design)
    build_views(design, parts, out / "views")
    meshes, rows, colors, names = records(design, parts)
    native = {k: mesh_mappers(v) for k, v in meshes.items()}
    import vtk

    names.update(reference_skin="NASA 参考翼面", webs="概念翼肋")
    box = bounds(rows)
    sheet(
        out / "wing-planform.png",
        "NASA CRM-HL 研究翼 · 平面形与后掠",
        rows,
        colors,
        names,
        box,
        native_image(native, rows, box, [0.25, -0.40, 2.6]),
    )
    native["reference_wing"] = (vtk.vtkPolyData(), native["reference_wing"][1])
    names.update(reference_skin="NASA 参考翼面边线", webs="概念翼肋")
    box = bounds(rows)
    sheet(
        out / "wing-internal.png",
        "展向截面与机翼内部结构",
        rows,
        colors,
        names,
        box,
        native_image(native, rows, box, [0.7, -1, 0.8]),
    )
    focus = [r for r in rows if r["part"] == measured[len(measured) // 2]["rib"]]
    box = bounds(focus)
    sheet(
        out / "rib-detail.png",
        "翼肋局部 · 曲面边界与减轻孔",
        focus,
        colors,
        names,
        box,
        native_image(native, focus, box, [0.14, -1, 0.32]),
    )
    report = {
        "source": {
            **source_info,
            "nasa_page": REFERENCE,
            "archive": URL,
            "archive_sha256": ARCHIVE_SHA,
            "native_length_units": units,
            "occt_length_unit": "mm",
        },
        "proposal_sha256": sha256(proposal_path.read_bytes()).hexdigest(),
        "request_sha256": sha256(
            (proposal_path.parent / "request.json").read_bytes()
        ).hexdigest()
        if (proposal_path.parent / "request.json").is_file()
        else None,
        "stations": measured,
        "operations": len(program["steps"]),
        "binder": {"web_gauge_m": gauge_m},
        "scope": "Open NASA reference loft. Study ribs follow real local upper/lower skin chains and close at the selected chord planes. Rib gauges and bores are concept details, not NASA structural data. Raw open section traces are preserved separately.",
    }
    save(out / "case_result.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "proposal", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    a = cli.parse_args()
    report = build(a.source, a.proposal, a.out)
    print(
        report["operations"],
        "model operations;",
        len(report["stations"]),
        "native rib stations",
    )
