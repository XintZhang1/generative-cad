"""Generate a checking fixture against the measured cylindrical bores in a native robot part."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.TopAbs import TopAbs_REVERSED

from deepseek_api import DeepSeek, FAMILY
from surface_reference import read_reference, inspect_reference

SOURCE = "https://github.com/rookidroid/movens/blob/af7835ca81f0c80e43b7e673adb585e2511bdd5b/cad/Gripper%20Left%20B.STEP"


def pivots(shape):
    groups = defaultdict(dict)
    for f in shape.Faces():
        if f.geomType() != "CYLINDER" or f.wrapped.Orientation() != TopAbs_REVERSED:
            continue
        c = BRepAdaptor_Surface(f.wrapped).Cylinder()
        if abs(c.Axis().Direction().Y()) < 0.999999:
            continue
        key = tuple(round(v, 6) for v in (c.Location().X(), c.Location().Z()))
        if key not in groups or c.Radius() < groups[key]["radius_mm"]:
            groups[key] = dict(x_mm=key[0], z_mm=key[1], radius_mm=c.Radius())
    return {f"axis_{i}": v for i, (_, v) in enumerate(sorted(groups.items()), 1)}


def replay(s, axes, steps, radial_gap, seat_gap, stock):
    geometry, meta = {}, {}
    lo = s.BoundingBox().ymin - seat_gap
    hi = s.BoundingBox().ymax
    for step in steps:
        op, name, *args = step
        if not isinstance(name, str) or not name.isidentifier() or name in geometry:
            raise ValueError("Supply a new feature ID")
        if op == "FIT_PIN" and len(args) == 2 and args[1] == "sliding_clearance":
            hole = axes[args[0]]
            x, z, r = hole["x_mm"], hole["z_mm"], hole["radius_mm"] - radial_gap
            pin = cq.Solid.makeCylinder(r, hi - lo, (x, lo, z), (0, 1, 0))
            gap = s.distance(pin)
            if not math.isclose(gap, radial_gap, abs_tol=0.005):
                raise ValueError(
                    "Gauge pin does not maintain the demanded running clearance"
                )
            meta[name] = dict(
                kind="pin", source_axis=args[0], x=x, z=z, r=r, measured_gap_mm=gap
            )
            geometry[name] = pin
        elif op == "TIE_PINS" and len(args) == 3 and args[-1] == "carrier_stock":
            a, b = [meta[k] for k in args[:2]]
            if (
                a["kind"] != "pin"
                or b["kind"] != "pin"
                or a["source_axis"] == b["source_axis"]
            ):
                raise ValueError("The carrier needs two distinct placed probes")
            x, z = (a["x"] + b["x"]) / 2, (a["z"] + b["z"]) / 2
            dx, dz = b["x"] - a["x"], b["z"] - a["z"]
            diameter = max(a["r"], b["r"]) * 2 + 2 * stock
            # In the XZ sketch the extrusion normal is -Y and sketch Y points towards +Z.
            plane = cq.Plane((x, lo, z), (1, 0, 0), (0, -1, 0))
            plate = (
                cq.Workplane(plane)
                .slot2D(
                    math.hypot(dx, dz) + diameter,
                    diameter,
                    math.degrees(math.atan2(dz, dx)),
                )
                .extrude(stock)
                .val()
            )
            if (
                s.distance(plate) < seat_gap - 0.001
                or max(plate.distance(geometry[k]) for k in args[:2]) > 0.001
            ):
                raise ValueError(
                    "The real jaw or a pin interferes with the carrier seating"
                )
            meta[name] = dict(kind="carrier", measured_gap_mm=s.distance(plate))
            geometry[name] = plate
        else:
            raise ValueError(
                f"Invalid {step}. FIT_PIN requires literal symbol sliding_clearance and TIE_PINS requires literal symbol carrier_stock."
            )
    if (
        {v.get("source_axis") for v in meta.values() if v["kind"] == "pin"} != set(axes)
        or sum(v["kind"] == "carrier" for v in meta.values()) != 1
        or len(meta) != len(axes) + 1
    ):
        raise ValueError(
            "A complete one-carrier checking fixture must locate all separate pivot bores"
        )
    return geometry, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s = read_reference(a.source)
    shape = inspect_reference(a.source, s)
    axes = pivots(s)
    bind = {"sliding_clearance": 0.05, "carrier_stock": 2.0, "seat_gap": 0.12}
    prompt = {
        "task": "Design a removable two-axis inspection gauge for a commercial-format open robot gripper jaw using every real pivot bore. Make individual sliding pins and connect them to a single rounded gauge backplate. Choose the feature names, the order and references. Return a JSON object with steps as arrays.",
        "surface_input": {
            "types": sorted(shape["surface_types"]),
            "features": {k: "inward stepped pivot bore, parallel Y" for k in axes},
        },
        "language": [
            ["FIT_PIN", "new_id", "measured_axis_id", "sliding_clearance"],
            ["TIE_PINS", "new_id", "pin_id", "other_pin_id", "carrier_stock"],
        ],
    }
    prompt["binding_names"] = ["sliding_clearance", "carrier_stock"]
    prompt["binding_rule"] = (
        "Copy a binding name exactly as written in binding_names. Invent only feature identifiers."
    )
    (a.out / "request.json").write_text(json.dumps(prompt, indent=2), encoding="utf8")
    provider = DeepSeek()
    for attempt in range(3):
        proposal = (
            json.loads(a.replay.read_bytes())
            if a.replay
            else provider.generate(
                "assist",
                "Design editable CAD sequences. Return valid JSON only. Use symbolic references, no literal dimensions.",
                prompt,
            )
        )
        (a.out / f"proposal-{attempt + 1}.json").write_text(
            json.dumps(proposal, indent=2), encoding="utf8"
        )
        try:
            objects, measured = replay(
                s,
                axes,
                proposal["steps"],
                bind["sliding_clearance"],
                bind["seat_gap"],
                bind["carrier_stock"],
            )
            break
        except (ValueError, TypeError, KeyError) as error:
            if a.replay or attempt == 2:
                raise
            prompt["diagnostic"] = str(error)
    assembly = cq.Assembly(name="Movens_fixture")
    assembly.add(s, name="open_robot_gripper", color=cq.Color(0.38, 0.51, 0.55))
    for name, obj in objects.items():
        assembly.add(obj, name=name, color=cq.Color(0.86, 0.59, 0.28))
    assembly.export(str(a.out / "gripper-gauge.step"))
    (a.out / "gauge.json").write_text(
        json.dumps(
            dict(
                reference=SOURCE,
                input=shape,
                unit="mm",
                axes=axes,
                bindings=bind,
                program=proposal,
                provider=FAMILY if not a.replay else "replayed supplied program",
                distance_checks=measured,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print("Surface-referenced gauge:", len(axes), "bore axes.", measured)


if __name__ == "__main__":
    main()
