"""Use a native automotive body surface to generate and replay inspection sections."""

import argparse
import json
import math
from pathlib import Path

import cadquery as cq
from deepseek_api import DeepSeek, FAMILY
from surface_reference import exact_section, inspect_reference, read_reference

DATASET = (
    "https://huggingface.co/datasets/neashton/drivaerml/blob/main/run_1/drivaer_1.step"
)
STATIONS = {"front_quarter": 0.25, "middle": 0.5, "rear_quarter": 0.75}


def candidates(shape):
    box = shape.BoundingBox()
    faces = []
    for face in shape.Faces():
        if face.geomType() not in ("BSPLINE", "BEZIER"):
            continue
        b = face.BoundingBox()
        if b.xlen < box.xlen * 0.07 or b.ylen < box.ylen * 0.07 or b.zlen < 2.0:
            continue
        if (b.zmax + b.zmin) / 2 < (box.zmin + box.zmax) / 2:
            continue
        faces.append(face)
    faces.sort(key=lambda f: f.Area(), reverse=True)
    return {f"panel_{i:02}": f for i, f in enumerate(faces[:4], 1)}


def replay(surfaces, steps):
    objects = {}
    profiles = []
    chosen = None
    for row in steps:
        op, name, ref, *rest = row
        if not name.isidentifier() or name in objects:
            raise ValueError("Feature names must be unique")
        if op == "USE_PANEL" and not rest and chosen is None:
            chosen = surfaces[ref]
            objects[name] = chosen
        elif (
            op == "SECTION"
            and len(rest) == 1
            and objects[ref] is chosen
            and chosen is not None
        ):
            t = STATIONS[rest[0]]
            bb = chosen.BoundingBox()
            x = (bb.xmin + t * bb.xlen) / 1000
            profile = exact_section(chosen, "X", x)
            if sum(e.Length() for e in profile.Edges()) <= 1:
                raise ValueError("Empty section at requested panel station")
            objects[name] = profile
            profiles.append((name, x, profile))
        else:
            raise ValueError("Use each reference after defining it.")
    if len({round(x, 8) for _, x, _ in profiles}) != len(STATIONS) or len(
        profiles
    ) != len(STATIONS):
        raise ValueError("Deliver three different real panel sections")
    return chosen, profiles


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--replay", type=Path)
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    body = read_reference(a.source)
    source = inspect_reference(a.source, body)
    (a.out / "source.json").write_text(json.dumps(source, indent=2), encoding="utf8")
    faces = candidates(body)
    if not faces:
        raise ValueError("No broad upper-body CAD surface qualifies for a die section.")
    choices = {}
    for name, f in faces.items():
        bb = f.BoundingBox()
        choices[name] = {
            "surface": f.geomType(),
            "axes": ["vehicle_length", "vehicle_width"],
            "trim_loops": len(f.Wires()),
            "width_vs_length": "wide" if bb.ylen > bb.xlen else "long",
            "area_rank": len(choices) + 1,
        }
    request = {
        "goal": "Select one broad upper body panel from an actual DrivAerML passenger vehicle for a surface inspection sketch. Place three distinct sections. Choose a panel, identifiers and dependency order. Return JSON with steps only.",
        "feature_candidates": choices,
        "station_symbols": list(STATIONS),
        "operations": [
            ["USE_PANEL", "new_name", "candidate_key"],
            ["SECTION", "new_name", "earlier_panel", "station_symbol"],
        ],
    }
    (a.out / "request.json").write_text(json.dumps(request, indent=2), encoding="utf8")
    provider = DeepSeek()
    for attempt in range(3):
        proposal = (
            json.loads(a.replay.read_bytes())
            if a.replay
            else provider.generate(
                "assist",
                "Return a valid JSON CAD program with symbolic dimensions only.",
                request,
            )
        )
        (a.out / f"proposal-{attempt + 1}.json").write_text(
            json.dumps(proposal, indent=2), encoding="utf8"
        )
        try:
            panel, profiles = replay(faces, proposal["steps"])
            break
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            if attempt == 2 or a.replay:
                raise
            request["diagnostic"] = str(exc)
    assy = cq.Assembly(name="DrivAerML_panel_inspection")
    assy.add(panel, name="source_surface", color=cq.Color(0.35, 0.61, 0.68))
    sections = []
    for name, x, section in profiles:
        assy.add(section, name=name, color=cq.Color(0.94, 0.49, 0.15))
        plane = cq.Plane((x * 1000, 0, 0), (0, 1, 0), (1, 0, 0))
        cq.exporters.exportDXF(
            cq.Workplane(plane).newObject(section.Edges()), str(a.out / (name + ".dxf"))
        )
        max_gap = max(panel.distance(v) for v in section.Vertices())
        if max_gap > 0.01 or not math.isfinite(max_gap):
            raise ValueError("A section endpoint is off the original automotive panel")
        sections.append(
            {
                "feature": name,
                "x_m": x,
                "section_edges": len(section.Edges()),
                "length_mm": sum(e.Length() for e in section.Edges()),
                "max_vertex_gap_mm": max_gap,
            }
        )
    assy.export(str(a.out / "body-panel-sections.step"))
    report = {
        "source": DATASET,
        "model": FAMILY if not a.replay else "replayed supplied program",
        "selected_program": proposal,
        "selected_surface_area_m2": panel.Area() / 1e6,
        "sections": sections,
    }
    (a.out / "inspection.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
