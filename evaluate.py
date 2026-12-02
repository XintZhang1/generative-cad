"""Blind symbolic decoding followed by separately dimension-bound comparison to published STEP."""

from collections import Counter
import hashlib
import json
import zipfile

import numpy as np

from command_lm import MODELS, load_lm
from fusion import FUSION, PREFIX, SYMBOLS
from history import DesignError
from kernel import volume, write_step
from prepare import ROOT, read_lines, write_json
from public_geometry import apply_public, step_bytes
from occupancy import shape_masks, score as grid_score
from refine import public_prefix, specialized
from ranking import choose, mixture, ranks, settings


def pilot_command(c):
    return (
        len(c) == 7
        and c[1] == "USE_LAST"
        and c[3] in ("JOIN", "CUT", "INTERSECT")
        and c[4] in ("FORWARD", "REVERSE")
        and c[5] == "NEW_LENGTH"
    )


def alternatives(n):
    return [("STOP",)] + [
        ("EXTRUDE", "USE_LAST", f"R{i}", mode, sign, "NEW_LENGTH", "END_OP")
        for i in range(n)
        for mode in ("JOIN", "CUT", "INTERSECT")
        for sign in ("FORWARD", "REVERSE")
    ]


def executable_choice(previous, sketch, ranked, length, budget=8, cost=0.0, on_failure=None):
    """All filtering uses only the visible body/sketch and the supplied symbol binding."""
    tried = {}

    def obtain(cmd):
        try:
            tried[cmd] = apply_public(previous, sketch, cmd, length)
        except (ValueError, RuntimeError) as exc:
            if on_failure is not None:
                on_failure(cmd,exc)
            tried[cmd] = None
        return tried[cmd]

    best = choose(ranked, obtain, volume(previous), cost, budget)
    if best is not None:
        return (*best, tried.get(ranked[0][0]))
    return ("STOP",), 0.0, previous, None, None


def public_scores(limit=0, model=None, split="test", variant="selected", given_region=False):
    config = settings() if variant == "selected" else {"mix": float(variant == "refined"), "cost": 0.0}
    base = model or load_lm()
    refined = specialized() if config["mix"] else base
    held = [r for r in read_lines(SYMBOLS) if r["split"] == split]
    eligible = [
        r
        for r in held
        if len(r["marks"]) >= 2
        and pilot_command(r["marks"][-1]["command"])
        and r["tokens"][r["marks"][-1]["start"] - 1] == "END_SKETCH"
    ]
    # Select cases before decoding or measuring any geometry. Count every selected case.
    selected = sorted(eligible, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[: limit or None]
    excluded, cases = Counter(), []
    example_dir = ROOT / "out" / "fusion_holdout"
    example_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(FUSION) as z:
        for index, row in enumerate(selected):
            part = row["id"]
            mark, before = row["marks"][-1], row["marks"][-2]
            try:
                raw = json.loads(z.read(PREFIX + part + ".json"))
                previous = step_bytes(z.read(PREFIX + f"{part}_{before['timeline']:04}.step"))
                # The visible sketch comes from the prefix timeline, never from the desired final feature.
                timeline = sorted(raw["timeline"], key=lambda a: a["index"])
                skey = next(
                    t["entity"]
                    for t in reversed(timeline)
                    if t["index"] < mark["timeline"] and raw["entities"][t["entity"]]["type"] == "Sketch"
                )
                sketch = raw["entities"][skey]
                prefix = row["tokens"][: mark["start"]]
                model_input = public_prefix(refined, prefix, sketch)
                authored = mark["command"]
                options = alternatives(len(sketch["profiles"]))
                if given_region:
                    # A separate assisted task simulates the designer explicitly selecting their profile.
                    options = [c for c in options if c[0] != "STOP" and c[2] == authored[2]]
                ranked = ranks(base, refined, prefix, sketch, options, config["mix"])
                length = 10 * abs(raw["entities"][mark["entity"]]["extent_one"]["distance"]["value"])
                cmd, score, predicted, rank, first_shape = executable_choice(
                    previous, sketch, ranked, length, cost=config["cost"]
                )

                end_options = [("STOP",), ("SKETCH",), ("EXTRUDE",)]
                predicted_termination = (
                    "STOP"
                    if cmd[0] == "STOP"
                    else mixture(
                        base.rank(prefix + list(cmd), end_options),
                        refined.rank(model_input + list(cmd), end_options),
                        config["mix"],
                    )[0][0][0]
                )
                # The final body is opened only after symbolic decoding and OCC feasibility filtering.
                target = step_bytes(z.read(PREFIX + part + ".step"))
                official = apply_public(previous, sketch, authored, length)
                if abs(volume(official) - volume(target)) > max(0.0001, volume(target) * 0.0001):
                    excluded["authored replay analytic volume error above 0.01%"] += 1
                    continue
                masks, cell = shape_masks([previous, official, target, predicted])
                prefix_mask, official_mask, target_mask, prediction_mask = masks
                ref_iou = grid_score(official_mask, target_mask, cell)["solid_iou"]
                if ref_iou < 0.995:
                    excluded["authored replay occupancy IoU below 0.995"] += 1
                    continue
                baseline = grid_score(prefix_mask, target_mask, cell)
            except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as exc:
                excluded["reference or prefix not replayable / " + str(exc)[:72]] += 1
                continue
            measured = {"solid_iou": 0.0, "symmetric_difference_mm3": None}
            valid, raw_iou = False, 0.0
            try:
                measured = grid_score(prediction_mask, target_mask, cell)
                valid = True
                if first_shape is predicted:
                    raw_iou = measured["solid_iou"]
                elif first_shape is not None:
                    (ma, mb), dx = shape_masks([first_shape, target])
                    raw_iou = grid_score(ma, mb, dx)["solid_iou"]
            except (DesignError, RuntimeError, ValueError):
                pass
            change = baseline["symmetric_difference_mm3"]
            relative = measured["symmetric_difference_mm3"] / change if valid and change > 1e-7 else None
            case = {
                "id": part,
                "predicted": list(cmd),
                "authored": authored,
                "score_in_grammar": score,
                "raw_top1": list(ranked[0][0]),
                "raw_iou_invalid_as_zero": raw_iou,
                "selected_rank": rank,
                "predicted_after_feature": predicted_termination,
                "requires_new_length": "NEW_LENGTH" in cmd,
                "top1_command_match": list(cmd) == authored,
                "top3_command_match": any(list(c) == authored for c, _ in ranked[:3]),
                "executable_with_shared_binding": valid,
                "solid_iou": measured["solid_iou"],
                "unchanged_prefix_iou": baseline["solid_iou"],
                "difference_over_target_feature_volume": relative,
                "reference_replay_iou": ref_iou,
            }
            if not cases and valid and split == "test" and variant == "selected" and not given_region:
                for key, shape in (("prefix", previous), ("predicted", predicted), ("authored", target)):
                    write_step(shape, example_dir / (key + ".step"))
                write_json(
                    example_dir / "comparison.json",
                    {**case, "scoring_only_length_mm": length, "visible_model_tokens": model_input},
                )
            cases.append(case)
            if (index + 1) % 20 == 0:
                print(
                    f"Final geometry {index + 1}/{len(selected)}; reference-certified {len(cases)}",
                    flush=True,
                )
    if not cases:
        raise RuntimeError("No certified evaluation cases: " + str(excluded))
    n = len(cases)
    result = {
        "dataset": "Fusion 360 Gallery Reconstruction r1.0.1",
        "split": split,
        "variant": variant,
        "ranking_settings": config,
        "held_out_programs": len(held),
        "region_condition": "authored profile supplied as a simulated user selection"
        if given_region
        else "autonomous region choice",
        "eligible_one_remaining_single_region_onesided_features": len(eligible),
        "preselected": len(selected),
        "reference_certified": n,
        "reference_exclusions": dict(excluded),
        "benchmark": "Prefix-only symbolic decoder, then up to 8 OCC feasibility checks with one shared authored length. Final IoU on a common 72^3 occupancy grid; invalid raw candidates score zero.",
        "top1_command_match": sum(c["top1_command_match"] for c in cases),
        "raw_top1_command_match": sum(c["raw_top1"] == c["authored"] for c in cases),
        "top3_command_match": sum(c["top3_command_match"] for c in cases),
        "valid_predictions_with_shared_binding": sum(c["executable_with_shared_binding"] for c in cases),
        "returned_unchanged_body": sum(c["predicted"] == ["STOP"] for c in cases),
        "returned_changed_body": sum(
            c["predicted"] != ["STOP"] and c["executable_with_shared_binding"] for c in cases
        ),
        "predicted_needs_independent_length": sum(c["requires_new_length"] for c in cases),
        "mean_final_solid_iou_invalid_as_zero": float(np.mean([c["solid_iou"] for c in cases])),
        "mean_raw_top1_iou_invalid_as_zero": float(np.mean([c["raw_iou_invalid_as_zero"] for c in cases])),
        "mean_unchanged_prefix_iou": float(np.mean([c["unchanged_prefix_iou"] for c in cases])),
        "near_exact_iou_0999": sum(c["solid_iou"] >= 0.999 for c in cases),
        "near_exact_and_predicted_stop": sum(
            c["solid_iou"] >= 0.999 and c["predicted_after_feature"] == "STOP" for c in cases
        ),
        "feature_difference_within_10_percent": sum(
            c["difference_over_target_feature_volume"] is not None
            and c["difference_over_target_feature_volume"] <= 0.1
            for c in cases
        ),
    }
    suffix = "_given_region" if given_region else ""
    write_json(MODELS / f"fusion_{split}_{variant}{suffix}.json", {**result, "cases": cases})
    if split == "test" and variant == "selected" and not given_region:
        write_json(MODELS / "fusion_evaluation.json", {**result, "cases": cases})
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--model", choices=["base", "refined", "selected"], default="selected")
    p.add_argument(
        "--given-region",
        action="store_true",
        help="separate assisted task with authored region explicitly supplied",
    )
    args = p.parse_args()
    public_scores(args.limit, split=args.split, variant=args.model, given_region=args.given_region)
