"""Design from a public, already-drawn sketch. The operator owns the new length D."""

import argparse
import json
from math import isfinite
from pathlib import Path
import zipfile
import numpy as np

from diffusion import sample
from evaluate import alternatives, executable_choice
from fusion import FUSION, PREFIX, SYMBOLS
from kernel import read_step, solid_volume, write_step
from prepare import ROOT, read_lines, write_json
from public_geometry import region_face, step_bytes
from rendering import conditions, fit_camera, save_rgb, studio_rgb, triangles
from refine import public_prefix, specialized
from ranking import ranks, settings


def visible_design(part, feature_number=-1):
    row = next((r for r in read_lines(SYMBOLS) if r["id"] == part), None)
    if row is None:
        raise ValueError("The part is outside the cleaned Fusion corpus.")
    marks = row["marks"]
    index = len(marks) - 1 if feature_number == -1 else feature_number - 1
    if not 1 <= index < len(marks):
        raise ValueError("Select an extrusion after the first body.")
    cursor, prev = marks[index], marks[index - 1]
    prefix = row["tokens"][: cursor["start"]]
    if prefix[-1] != "END_SKETCH":
        raise ValueError("This entry point needs a visible, completed sketch.")
    with zipfile.ZipFile(FUSION) as archive:
        raw = json.loads(archive.read(PREFIX + part + ".json"))
        before = [s for s in raw["timeline"] if s["index"] < cursor["timeline"]]
        latest = max(
            (s for s in before if raw["entities"][s["entity"]]["type"] == "Sketch"), key=lambda s: s["index"]
        )
        sketch = raw["entities"][latest["entity"]]
        body = step_bytes(archive.read(PREFIX + f"{part}_{prev['timeline']:04}.step"))
    return prefix, sketch, body


def suggest(engine, part, depth=None, feature_number=-1, size=250, region=None, mode=None):
    prefix, sketch, previous = visible_design(part, feature_number)
    if engine.public_policy is None:
        engine.public_policy = specialized(engine.model_dir, engine.device)
    config = settings(engine.model_dir)
    model_input = public_prefix(engine.public_policy, prefix, sketch) if config["mix"] > 0 else prefix
    options = alternatives(len(sketch["profiles"]))
    if region or mode:
        options = [
            c
            for c in options
            if c[0] != "STOP" and (not region or c[2] == region) and (not mode or c[3] == mode)
        ]
        if not options:
            raise ValueError("The selected region or Boolean operation is unavailable in this sketch.")
    ranked = ranks(engine.policy, engine.public_policy, prefix, sketch, options, config["mix"])
    from cad_sequence import context
    def tape(c):
        action="_".join((c[0],c[3],c[4])) if c[0]!="STOP" else "STOP"
        return [{"op":"Sketch","id":"sketch"},{"op":action,"id":"feature","on":"sketch"}]
    prior=engine.evidence.factors()
    if prior:
        ranked=sorted(((c,p*prior.get("fusion:"+context(tape(c)),1.0)) for c,p in ranked),key=lambda row:-row[1])
    def failed(c,exc):
        doc={"dialect":"fusion","history":tape(c),"part":part,"feature":feature_number,"command":list(c),"depth_mm":depth}
        engine.evidence.record(doc,exc)
        engine.evidence.wake()
    cmd, score = ranked[0]
    proposed, rank = None, None
    if depth is not None:
        if not isfinite(depth) or depth<=0:
            raise ValueError("D must be a positive finite length in mm.")
        cmd, score, proposed, rank, _ = executable_choice(
            previous, sketch, ranked, depth, cost=config["cost"],on_failure=failed
        )
    elif cmd[0] == "STOP":
        proposed = previous
    meshes = [triangles(previous)]
    if proposed is not None:
        meshes.append(triangles(proposed))
    camera = fit_camera(meshes)
    current = studio_rgb(conditions(meshes[0], camera, size))
    highlighted = None
    if cmd[0] != "STOP":
        try:
            region_geometry = list(sketch["profiles"].values())[int(cmd[2][1:])]
            face, _ = region_face(sketch, region_geometry)
            tri = triangles(face)
            two_sided = np.concatenate((tri, tri[:, [0, 2, 1]]))
            mask = conditions(two_sided, camera, size)[:, :, 0] != 0
            if mask.any():
                current[mask] = (0.6 * current[mask] + 0.4 * np.array([247, 180, 66])).astype(np.uint8)
                edge = mask.copy()
                for axis in (0, 1):
                    edge &= np.roll(mask, 1, axis=axis) & np.roll(mask, -1, axis=axis)
                current[mask & ~edge] = [193, 112, 24]
                highlighted = cmd[2]
        except (ValueError, RuntimeError):
            pass
    picture = None
    if proposed is not None:
        buffer = conditions(meshes[-1], camera, size)
        picture = sample(engine.diffusion, buffer[None])[0]
    result = {
        "part": part,
        "visible_tokens": model_input,
        "command": list(cmd),
        "score_in_grammar": score,
        "rank_after_binding": rank,
        "visible_regions": [f"R{i}" for i in range(len(sketch["profiles"]))],
        "user_selection": {"region": region, "mode": mode},
        "highlighted_region": highlighted,
        "bindings_mm": {"D": depth},
        "unbound": ["D"] if proposed is None else [],
        "initial_symbolic_candidates": [list(c) for c, _ in ranked[:3]],
    }
    return result, previous, proposed, current, picture


if __name__ == "__main__":
    from run import Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part")
    parser.add_argument("--depth", type=float, help="operator binding D, in mm")
    parser.add_argument("--extrusion", type=int, default=-1, help="one-based index, default last")
    parser.add_argument("--region", help="optional existing sketch region selected by the user, e.g. R0")
    parser.add_argument("--mode", choices=["JOIN", "CUT", "INTERSECT"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result, current, predicted, img, preview = suggest(
        Engine(), args.part, args.depth, args.extrusion, region=args.region, mode=args.mode
    )
    out = args.out or ROOT / "out" / ("public_" + args.part) / (
        "symbolic" if args.depth is None else f"D_{args.depth:g}"
    )
    out.mkdir(parents=True, exist_ok=True)
    write_step(current, out / "current.step")
    save_rgb(img, out / "current.png")
    if predicted is not None:
        write_step(predicted, out / "predicted.step")
        solid_volume(read_step(out / "predicted.step"))
        save_rgb(preview, out / "predicted.png")
    write_json(out / "result.json", result)
    print(result["command"], "unbound", result["unbound"], out.resolve())
