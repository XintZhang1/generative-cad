"""Generate the drive flange checkpoint using the model and validate it against its engineering brief."""

import json
import math
from pathlib import Path

from intranet.compiler import Rejection
from intranet.session import EngineeringSession

ROOT = Path(__file__).resolve().parents[1]


def flange_job():
    mm = {
        "zero": 0,
        "outer_r": 50,
        "face_r": 49,
        "disc_h": 8,
        "land_h": 1,
        "deck_z": 9,
        "hub_foot_r": 29,
        "hub_r": 25,
        "blend_h": 3,
        "hub_z": 12,
        "hub_h": 14,
        "top_z": 26,
        "bore_r": 12,
        "bolt_r": 3.5,
        "below": -1,
        "through_h": 32,
        "bolt_cut_h": 12,
        "pilot_r": 19,
        "pilot_h": 5,
        "pilot_bore_h": 8,
        "pilot_bore_z": 25,
        "spot_r": 7,
        "spot_z": 6,
        "spot_h": 5,
        "relief_r": 6.5,
        "relief_z": 3,
        "relief_h": 9,
        "relief_x": 0,
        "relief_y": -37,
    }
    for i in range(6):
        t = math.tau * i / 6
        mm[f"bolt_{i + 1}_x"] = round(38 * math.cos(t), 8)
        mm[f"bolt_{i + 1}_y"] = round(38 * math.sin(t), 8)
    return {
        "project": "输出端定位法兰",
        "units": "m",
        "brief": (
            "Design a metric drive-output flange around the Z spindle axis. Flange consists of a disc "
            "outer_r from zero to disc_h, an outer chamfer (full shallow frustum over land_h from outer_r "
            "to face_r), and a reinforcing boss from deck_z: frustum from hub_foot_r to hub_r over blend_h, "
            "then straight hub from hub_z through hub_h. Drill the central bore and six through holes on the "
            "supplied bolt centres. In the same coordinates prepare three separate construction solids for "
            "the next designer session: a hollow optional pilot ring whose lower face is exactly at top_z (pilot_bore_z is exclusively the cutting tool origin) of outer pilot_r, bore_r "
            "and height pilot_h, a spotface tool at bolt_5 at spot_z for spot_h with spot_r, and a lightening "
            "pocket tool at (relief_x,relief_y,relief_z) with relief_r and relief_h. Keep these separate, "
            "outside the initial flange operation tree. Output their references under the declared names."
        ),
        "outputs": ["flange", "pilot", "spot_tool", "relief_tool"],
        "bindings": {k: v / 1000 for k, v in mm.items()},
    }


def verify_flange(geom, program, ids, job):
    s = program.symbols

    def frustum(a, b, h):
        return math.pi * h * (a * a + a * b + b * b) / 3

    vol = (
        math.pi * s["outer_r"] ** 2 * s["disc_h"]
        + frustum(s["outer_r"], s["face_r"], s["land_h"])
        + frustum(s["hub_foot_r"], s["hub_r"], s["blend_h"])
        + math.pi * s["hub_r"] ** 2 * s["hub_h"]
        - math.pi * s["bore_r"] ** 2 * s["top_z"]
        - 6 * math.pi * s["bolt_r"] ** 2 * s["deck_z"]
    )
    expected = {
        "flange": vol,
        "pilot": math.pi * (s["pilot_r"] ** 2 - s["bore_r"] ** 2) * s["pilot_h"],
        "spot_tool": math.pi * s["spot_r"] ** 2 * s["spot_h"],
        "relief_tool": math.pi * s["relief_r"] ** 2 * s["relief_h"],
    }
    points = [
        (ids["flange"], (s[f"bolt_{i}_x"], s[f"bolt_{i}_y"], 0.004))
        for i in range(1, 7)
    ]
    points.extend(
        [
            (ids["flange"], (0, 0, 0.019)),
            (ids["flange"], (0.016, 0, 0.019)),
            (ids["pilot"], (0.016, 0, 0.028)),
            (ids["spot_tool"], (s["bolt_5_x"], s["bolt_5_y"], 0.008)),
            (ids["relief_tool"], (0, -0.037, 0.007)),
        ]
    )
    expected_points = ["outside"] * 7 + ["inside"] * 4
    # A correct volume alone cannot detect an axially shifted pilot ring.
    for part, x, y, bottom, height in [
        ("pilot", (s["bore_r"] + s["pilot_r"]) / 2, 0.0, s["top_z"], s["pilot_h"]),
        ("spot_tool", s["bolt_5_x"], s["bolt_5_y"], s["spot_z"], s["spot_h"]),
        ("relief_tool", s["relief_x"], s["relief_y"], s["relief_z"], s["relief_h"]),
    ]:
        for z, location in (
            (bottom - height * 0.05, "outside"),
            (bottom + height * 0.05, "inside"),
            (bottom + height * 0.95, "inside"),
            (bottom + height * 1.05, "outside"),
        ):
            points.append((ids[part], (x, y, z)))
            expected_points.append(location)
    stats, answers = geom.inspect(program.commands, probes=points)
    diff = {k: stats[i]["volume_m3"] - expected[k] for k, i in ids.items()}
    failures = [
        {
            "part": next(k for k, idx in ids.items() if idx == ref),
            "point_m": xyz,
            "expected": want,
            "observed": got,
        }
        for (ref, xyz), want, got in zip(points, expected_points, answers, strict=True)
        if want != got
    ]
    if any(abs(v) > 1e-11 for v in diff.values()) or failures:
        raise Rejection(
            "FLANGE_CHECK",
            json.dumps({"volume_errors_m3": diff, "material_failures": failures}),
        )
    return {"volumes_m3": expected, "point_checks": len(points)}


def build(geometry, model, path):
    session = EngineeringSession(model, geometry, flange_job(), verify=verify_flange)
    try:
        for _ in range(140):
            offer = session.next()
            if offer["status"] == "rejected":
                continue
            result = session.accept(offer["ticket"])
            if result["status"] == "complete":
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        session.trace(), ensure_ascii=False, separators=(",", ":")
                    ),
                    encoding="utf8",
                )
                return session.finished
        raise RuntimeError("Flange failed verification within the trial budget")
    finally:
        session.close()
