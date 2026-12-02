"""Audit held-out author imitation against training-only command frequency baselines."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from command_lm import CONTEXT
from kernel_tokens import contract_hash
from prepare import ROOT
from cad_sequence import symbolic_view
from sequence_model import STOP, SequencePolicy, encode, vocabulary


def support_intent_check():
    from copy import deepcopy
    from math import dist, pi
    import cadquery as cq

    from cad_sequence import replay
    from local_topology import GEOMETRIC_M, MM_PER_M

    fixture = ROOT / "examples/selection_intent_m.json"
    global_highest = json.loads(fixture.read_text(encoding="utf8"))
    left_branch = deepcopy(global_highest)
    steps = {step["id"]: step for step in left_branch["history"]}
    steps["highest"]["on"] = "left"
    steps["pair"]["on"] = "part"
    left_branch["history"].remove(steps["pair"])
    left_branch["history"].append(steps["pair"])

    results = {}
    for name, program in (
        ("global_highest", global_highest),
        ("source_scoped", left_branch),
    ):
        b = program["bindings"]
        left, radius, width = b["left_height"], b["diameter"] / 2, b["width"]
        edits = []
        for height in (b["right_height"], 2 * left - b["right_height"]):
            b["right_height"] = height
            solid = cq.Shape.cast(replay(program).construction_shape)
            circles = sorted(
                (edge for edge in solid.Edges() if edge.geomType() == "CIRCLE"),
                key=lambda edge: edge.Center().z,
            )
            rims = [
                tuple(n / MM_PER_M for n in edge.Center().toTuple()) for edge in circles
            ]
            valid = solid.isValid() and len(solid.Solids()) == 2 and len(rims) == 2
            radii_ok = all(
                abs(edge.radius() / MM_PER_M - radius) <= GEOMETRIC_M
                for edge in circles
            )
            intents = {}
            for intent, use_right in (
                ("keep_left", False),
                ("follow_highest", height > left),
            ):
                x, thickness = (b["spacing"], height) if use_right else (0, left)
                targets = [(x, 0, z) for z in (-thickness / 2, thickness / 2)]
                expected_volume = (
                    width**2 * (left + height) - pi * radius**2 * thickness
                )
                volume_error = abs(solid.Volume() / MM_PER_M**3 - expected_volume)
                intents[intent] = (
                    valid
                    and radii_ok
                    and all(
                        dist(measured, expected) <= GEOMETRIC_M
                        for measured, expected in zip(rims, targets)
                    )
                    and volume_error <= (solid.Area() / MM_PER_M**2) * GEOMETRIC_M
                )
            edits.append(
                {"right_height_m": height, "valid_brep": valid, "intent_pass": intents}
            )
        results[name] = {
            "edits": edits,
            "all_edits_pass": {
                intent: all(e["intent_pass"][intent] for e in edits)
                for intent in ("keep_left", "follow_highest")
            },
        }
    return {
        "fixture": "examples/selection_intent_m.json",
        "routes": "Two written routes scored against independent geometric assertions.",
        "results": results,
    }


def audit(corpus, evidence, checkpoints, test_parts=120):
    from state_training import jobs

    if test_parts < 1:
        raise ValueError("The frozen test-part count must be positive.")
    expected_ids = {
        r["id"] for r in jobs(corpus, {"train": 0, "val": 0, "test": test_parts})
    }
    policy = SequencePolicy(checkpoints, kernel_candidate=True)
    if policy.state is None:
        raise ValueError(
            "The fitting run and the kernel observation schema must match."
        )
    model = policy.model
    valid = [op for op in [*vocabulary(), STOP] if "OP." + op in model.lookup]
    ids = [model.lookup["OP." + op] for op in valid]
    counts, transitions = Counter(), defaultdict(Counter)
    signatures, test_documents = set(), {}
    train_parts = 0
    for line in corpus.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["signature"]
        if key in signatures:
            raise ValueError(f"Repeated part signature in audit corpus: {key}")
        signatures.add(key)
        if row["split"] == "test":
            test_documents[key] = row["document"]
        if row["split"] == "train":
            ops = [step["op"] for step in row["document"]["history"]]
            train_parts += 1
            for before, after in zip(ops, [*ops[1:], STOP]):
                counts[after] += 1
                transitions[before][after] += 1

    def prior(previous=None):
        local = transitions.get(previous, {})
        return sorted(valid, key=lambda op: (-local.get(op, 0), -counts[op], op))[:3]

    marginal = prior()
    predictions, excluded = [], Counter()
    seen = set()
    version = contract_hash()
    with torch.inference_mode():
        for line in evidence.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["split"] != "test":
                continue
            part_signature, suffix = row["id"].rsplit(".", 1)
            if row["id"] not in expected_ids or row["id"] in seen:
                raise ValueError(
                    "The prefix must belong to a unique held-out part and position."
                )
            seen.add(row["id"])
            doc, at = test_documents[part_signature], int(suffix)
            history = doc["history"]
            if not 1 <= at <= len(history):
                raise ValueError("Prefix position is outside the held-out part.")
            expected = history[at]["op"] if at < len(history) else STOP
            if expected != row["label"]:
                raise ValueError(
                    "Held-out author label differs from the frozen source."
                )
            if "state" not in row:
                excluded[row["excluded"]] += 1
                continue
            if row["contract"] != version:
                raise ValueError(
                    "Recollect prefix states with the current kernel schema."
                )
            prefix = {**doc, "history": history[:at]}
            if at < len(history):
                prefix.pop("result", None)
            if encode(symbolic_view(prefix)) != row["prefix"]:
                raise ValueError("Held-out model input differs from the frozen source.")
            previous = history[at - 1]["op"]
            tops = {
                "global_frequency": marginal,
                "previous_op_frequency": prior(previous),
            }
            x = torch.tensor(
                [model.ids(row["prefix"][-CONTEXT:])], device=model.word.weight.device
            )
            for method, state in (
                ("history", None),
                ("full", policy.state([row["state"]])),
            ):
                top = model(x, state)[0, -1, ids].topk(3).indices.tolist()
                tops[method] = [valid[i] for i in top]
            predictions.append((part_signature, row["label"], tops))

    if expected_ids != seen:
        raise ValueError(
            f"Missing {len(expected_ids - seen)} frozen prefix outcomes. Record explicit exclusions."
        )

    labels = Counter(label for _, label, _ in predictions)
    if not labels:
        raise ValueError("No held-out prefix records to evaluate.")
    approaches = list(predictions[0][2])
    scores = {}
    for method in approaches:
        hits = Counter(
            label for _, label, tops in predictions if label == tops[method][0]
        )
        scores[method] = {
            "top1": sum(hits.values()),
            "top3": sum(label in tops[method] for _, label, tops in predictions),
            "macro_top1_recall_observed_ops": sum(
                hits[op] / n for op, n in labels.items()
            )
            / len(labels),
        }

    by_part = defaultdict(list)
    for part, label, tops in predictions:
        delta = int(label in tops["full"]) - int(label in tops["history"])
        by_part[part].append(delta)
    blocks = list(by_part.values())
    totals = np.array([sum(b) for b in blocks])
    sizes = np.array([len(b) for b in blocks])
    sampled = np.random.default_rng(731).integers(len(blocks), size=(4000, len(blocks)))
    spreads = totals[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return {
        "protocol": "Predict the next author operation over the whole decoder vocabulary. Engine-valid alternatives and user preferences require separate evaluation.",
        "corpus_sha256": sha256(corpus.read_bytes()).hexdigest(),
        "prefix_file_sha256": sha256(evidence.read_bytes()).hexdigest(),
        "weights_sha256": {
            name: sha256((checkpoints / name).read_bytes()).hexdigest()
            for name in ("sequence.pt", "kernel_state.pt")
        },
        "training_parts": train_parts,
        "training_transition_count": counts.total(),
        "training_top_operations": counts.most_common(5),
        "test_parts": len(by_part),
        "scheduled_test_parts": len({item.rsplit(".", 1)[0] for item in expected_ids}),
        "scheduled_test_prefixes": len(expected_ids),
        "test_prefixes": len(predictions),
        "excluded_prefixes": excluded,
        "test_observed_operation_count": len(labels),
        "test_support_by_op": dict(labels.most_common()),
        "scores": scores,
        "support_intent": support_intent_check(),
        "paired_95pct_interval_top3_full_minus_history": np.quantile(
            spreads, [0.025, 0.975]
        ).tolist(),
        "resampling": "4000 paired bootstrap draws by held-out part signature, seed 731. Generator-template independence was not tested.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, default=ROOT / "data/zero-to-cad/cases.jsonl")
    p.add_argument(
        "--prefixes", type=Path, default=ROOT / ".cad/kernel-learning/prefixes.jsonl"
    )
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--test-parts",
        type=int,
        default=120,
        help="Test-part budget used for prefix collection.",
    )
    a = p.parse_args()
    result = audit(a.corpus, a.prefixes, a.models, a.test_parts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"prefixes": result["test_prefixes"], "scores": result["scores"]}))
