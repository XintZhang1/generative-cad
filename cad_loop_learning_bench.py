"""Reload the shipped CPU policy, check held-out decisions, and time complete candidate scoring."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from cad_loop_learning import features, load_adapter
from cad_loop_learning_study import result_return
from workflow_runtime import WorkflowPredictor
from workflow_train import write_json


def timing(samples):
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[(95 * len(samples) - 1) // 100],
    }


def released_scores(archive, checkpoint, records, threads):
    """Evaluate the archived predictor with its own interpreter import path."""
    evaluator = """
import json, sys, torch
from workflow_runtime import WorkflowPredictor
torch.set_num_threads(int(sys.argv[2]))
engine = WorkflowPredictor.load(sys.argv[1], device='cpu')
requests = json.load(sys.stdin)
json.dump([engine.score_actions(*request) for request in requests], sys.stdout)
"""
    with TemporaryDirectory() as directory:
        result = subprocess.run(
            [sys.executable, "-c", evaluator, str(checkpoint.resolve()), str(threads)],
            cwd=directory,
            env={
                **os.environ,
                "PYTHONPATH": str(archive.resolve()),
                "CUDA_VISIBLE_DEVICES": "-1",
            },
            input=json.dumps(records),
            text=True,
            capture_output=True,
        )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def main(args):
    if args.repeats < 1 or args.threads < 1:
        raise ValueError("Expected a positive timing budget and CPU thread count")
    torch.set_num_threads(args.threads)
    with args.checkpoint.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
        source.seek(0)
        engine = WorkflowPredictor.load(source, device="cpu")
    adapter = load_adapter(args.policy, digest)
    evaluation = json.loads((args.study / "evaluation.json").read_bytes())
    by_project = {}
    for cases in evaluation["return_and_stages"].values():
        for case in cases:
            by_project.setdefault(case["project"], []).append(case)
    measured = {}
    requests, current_scores = [], []
    compared = decisions = 0
    max_expected_difference = 0.0
    with torch.no_grad(), (args.study / "transitions.jsonl").open() as records:
        for row in records:
            project = json.loads(row)
            if project["project"] not in by_project:
                continue
            actions = [packet["tokens"] for packet in project["pool"]]
            for case in by_project[project["project"]]:
                context = project["context"].copy()
                context.insert(context.index("passage") + 1, case["intent"])
                x, base = features(engine, context, actions)
                scores = engine.score_actions(context, actions)
                if not torch.equal(torch.tensor(scores), base):
                    raise AssertionError("Base ranking changed")
                if args.archive:
                    requests.append([context, actions])
                    current_scores.append(scores)
                logits = adapter(x, base)[0]
                if logits.argmax().item() != case["selected"]:
                    raise AssertionError("Archived learned decision changed")
                labels = [
                    result_return(project["executed"][str(i)], case["intent"])[0]
                    for i in range(len(actions))
                ]
                expected = (logits.softmax(0) @ torch.tensor(labels).float()).item()
                max_expected_difference = max(
                    max_expected_difference, abs(expected - case["expected_success"])
                )
                compared += len(scores)
                decisions += 1
            if project["split"] == "public":
                calls = [
                    ("decoder", lambda: engine.score_actions(context, actions)),
                    (
                        "decoder_and_policy",
                        lambda: adapter.scores(engine, context, actions),
                    ),
                    ("cached_policy", lambda: adapter(x, base)),
                ]
                samples = {name: [] for name, _ in calls}
                for i in range(args.repeats + 1):
                    offset = i % len(calls)
                    for name, call in calls[offset:] + calls[:offset]:
                        start = perf_counter()
                        call()
                        if i:
                            samples[name].append((perf_counter() - start) * 1000)
                measured[project["project"]] = {
                    "candidates": len(actions),
                    "timings": {
                        name: timing(values) for name, values in samples.items()
                    },
                }
    if max_expected_difference > 1e-6 or decisions != sum(
        map(len, by_project.values())
    ):
        raise AssertionError("Archived probabilities or decision count changed")
    archive_check = None
    if args.archive:
        previous = released_scores(
            args.archive, args.checkpoint, requests, args.threads
        )
        if previous != current_scores:
            raise AssertionError(
                "Candidate scores differ from the independent release archive"
            )
        with args.archive.open("rb") as stream:
            archive_check = dict(
                archive_sha256=file_digest(stream, "sha256").hexdigest(),
                bit_equal_candidate_scores=sum(map(len, previous)),
            )
    write_json(
        args.out,
        dict(
            decoder_sha256=digest,
            threads=args.threads,
            repeats_per_fixture=args.repeats,
            decisions=decisions,
            bit_equal_candidate_scores=compared,
            maximum_expected_success_difference=max_expected_difference,
            independent_release=archive_check,
            measurements=measured,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    parser.add_argument(
        "--policy", type=Path, default=Path("models/passage_branch_policy.pt")
    )
    parser.add_argument(
        "--study", type=Path, default=Path("out/cpu-loop/learn-interactions")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional independently released offline runtime ZIP",
    )
    parser.add_argument("--repeats", type=int, default=25)
    main(parser.parse_args())
