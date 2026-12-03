"""Reproduce stopping from consecutive real prefixes, freezing weights and the sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch

from cad_sequence import replay
from evidence import Evidence, ROOT
from sequence_corpus import CORPUS, DATASET, REVISION
from legacy_sequence_runtime import SAFETY_STEPS, SequenceService, checked_rollout


CASE = "5c6512ae-9182-fc5e-05b1-b23c3735d060"
DATUM = {
    "id": "face_datum",
    "objective": "Establish a workplane on the solid.",
    "allowed_ops": ["faces", "workplane"],
    "exit": {"active_op": "workplane", "kernel_all": ["BODY.ONE_SOLID"]},
}


def build(corpus, models):
    with Path(corpus).open(encoding="utf8") as stream:
        row = next(r for line in stream if (r := json.loads(line))["id"] == CASE)
    assert row["split"] == "test"
    doc = row["document"]
    scenarios = [
        ("complete_prefix", 17, None, None),
        ("edge_treatment", 16, None, None),
        ("after_hole", 15, None, None),
        ("datum_from_solid", 3, DATUM, None),
        ("datum_from_face", 4, DATUM, None),
        ("datum_already_present", 5, DATUM, None),
        ("datum_with_user_cap", 3, DATUM, 1),
        (
            "datum_waiting_for_binding",
            3,
            {**DATUM, "required_bindings": ["fixture_clearance"]},
            None,
        ),
        (
            "sketch_constraint_without_sketch",
            3,
            {
                "id": "sketch_constraint",
                "objective": "Apply a dimensional sketch constraint.",
                "allowed_ops": ["constrain"],
                "exit": {"active_op": "constrain"},
            },
            None,
        ),
    ]
    runs = []
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        # Freeze failure priors per scenario so sibling runs cannot affect each other's ranking.
        for name, n, stage, horizon in scenarios:
            store = Evidence(
                state_dir=Path(tmp) / name, version="unversioned", model_dir=models
            )
            svc = SequenceService(evidence=store)
            history = doc["history"][:n]
            current = replay({**doc, "history": history, "result": history[-1]["id"]})
            final, actions, first, trace, reason = checked_rollout(
                svc, current, horizon=horizon, stage=stage
            )
            runs.append(
                {
                    "name": name,
                    "prefix_length": n,
                    "prefix_result": history[-1]["id"],
                    "stage": stage,
                    "user_limit": horizon,
                    "stop": reason,
                    "executed_actions": sum(x["status"] == "executed" for x in actions),
                    "proposals": [
                        {
                            k: x[k]
                            for k in ("op", "status", "probability", "unbound")
                            if k in x
                        }
                        for x in actions
                    ],
                    "first_options": [
                        {
                            k: x[k]
                            for k in (
                                "op",
                                "status",
                                "probability",
                                "rank_before_replay",
                            )
                        }
                        for x in first
                    ],
                    "trace": trace,
                    "volume_mm3": final.volume,
                    "active_result": final.document.get("result"),
                }
            )
    return {
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "id": CASE,
        "split": row["split"],
        "document": doc,
        "model_sha256": {
            f: sha256((Path(models) / f).read_bytes()).hexdigest()
            for f in ("sequence.pt", "sequence_templates.json", "kernel_state.pt")
        },
        "source_sha256": {
            f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in (
                "sequence_model.py",
                "sequence_runtime.py",
                "process_stage.py",
                "cad_sequence.py",
                "kernel_tokens.py",
            )
        },
        "safety_max": SAFETY_STEPS,
        "run_mode": "local",
        "failure_priors": "fresh per prefix",
        "scope": "One public test part, selected to demonstrate stopping. The datum contract is supplied by the evaluator. These examples do not estimate stopping accuracy.",
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS / "cases.jsonl")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.corpus, args.models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print([(r["name"], r["executed_actions"], r["stop"]) for r in result["runs"]])
