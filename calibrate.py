"""Select ranking settings by final geometry on validation projects, before evaluating test projects."""

from itertools import product
import json
import zipfile
import numpy as np

from command_lm import MODELS, load_lm
from evaluate import alternatives
from fusion import FUSION, PREFIX, SYMBOLS
from kernel import volume
from occupancy import shape_masks, score
from prepare import read_lines, write_json
from public_geometry import apply_public, step_bytes
from ranking import choose, mixture
from refine import region_context, specialized


def calibrate():
    base, fitted = load_lm(), specialized()
    # Stratification and membership are fixed by the previously verified reference replay.
    valid_ids = [r["id"] for r in json.loads((MODELS / "fusion_val_base.json").read_text())["cases"]]
    ids = set(valid_ids[::2])
    mixes, costs = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 1.0, 3.0, 6.0, 12.0]
    scores = {k: [] for k in product(mixes, costs)}
    with zipfile.ZipFile(FUSION) as z:
        for row in read_lines(SYMBOLS):
            part = row["id"]
            if part not in ids or row["split"] != "val":
                continue
            raw = json.loads(z.read(PREFIX + part + ".json"))
            prev, mark = row["marks"][-2:]
            skey = next(
                t["entity"]
                for t in sorted(raw["timeline"], key=lambda t: -t["index"])
                if t["index"] < mark["timeline"] and raw["entities"][t["entity"]]["type"] == "Sketch"
            )
            sketch = raw["entities"][skey]
            prefix = row["tokens"][: mark["start"]]
            candidates = alternatives(len(sketch["profiles"]))
            a = base.rank(prefix, candidates)
            b = fitted.rank(region_context(prefix, sketch), candidates)
            current = step_bytes(z.read(PREFIX + f"{part}_{prev['timeline']:04}.step"))
            length = 10 * abs(raw["entities"][mark["entity"]]["extent_one"]["distance"]["value"])
            prior_volume = volume(current)
            geometries, choices = {("STOP",): current}, {}

            def build(c):
                if c not in geometries:
                    try:
                        geometries[c] = apply_public(current, sketch, c, length)
                    except (ValueError, RuntimeError):
                        geometries[c] = None
                return geometries[c]

            for mix in mixes:
                ranked = mixture(a, b, mix)
                for cost in costs:
                    pick = choose(ranked, build, prior_volume, cost)
                    choices[mix, cost] = pick[0] if pick else ("STOP",)
            target = step_bytes(z.read(PREFIX + part + ".step"))
            oracle = {}
            for c in set(choices.values()):
                (x, y), cell = shape_masks([geometries[c], target])
                oracle[c] = score(x, y, cell)["solid_iou"]
            for k, cmd in choices.items():
                scores[k].append(oracle[cmd])
            if len(scores[0.0, 0.0]) % 20 == 0:
                print("Ranking validation designs", len(scores[0.0, 0.0]), flush=True)
    best = max(scores, key=lambda k: np.mean(scores[k]))
    result = {
        "selected": {"mix": best[0], "cost": best[1]},
        "split": "val",
        "designs": len(ids),
        "criterion": "mean 72^3 occupancy IoU to authored final STEP, alternating certified validation designs",
        "experiments": [
            {"mix": k[0], "cost": k[1], "mean_iou": float(np.mean(v))} for k, v in scores.items()
        ],
    }
    write_json(MODELS / "public_ranking.json", result)
    print("Validation selected", best, np.mean(scores[best]), flush=True)


if __name__ == "__main__":
    calibrate()
