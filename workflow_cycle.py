"""Run a local, paired preference update, retaining the parent and both candidates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

from workflow_train import write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--extra-data", type=Path, action="append", default=[])
    cli.add_argument(
        "--feedback",
        type=Path,
        required=True,
        help="Pairs exported by the replay verifier",
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=180)
    cli.add_argument("--seed", type=int, default=179)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    if args.steps <= 0:
        cli.error("Training steps must be positive")
    feedback = [
        json.loads(line)
        for line in args.feedback.read_text(encoding="utf8").splitlines()
        if line
    ]
    if not feedback or len({r["episode_id"] for r in feedback}) != len(feedback):
        cli.error("Provide a nonempty export of unique reviewed episodes")
    args.out.mkdir(parents=True, exist_ok=False)
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    architecture = parent["architecture"]
    limit = parent["output_limit"]
    del parent
    options = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("workflow_train.py")),
        "--data",
        str(args.data),
        "--init",
        str(args.parent),
        "--output-limit",
        str(limit),
        "--steps",
        str(args.steps),
        "--check-every",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--lr",
        "0.00007",
        "--tokens",
        "1536",
        "--batch",
        "24",
        "--val-rows",
        "96",
        "--device",
        args.device,
        "--feedback-replay",
        "paired",
        "--feedback",
        str(args.feedback),
    ]
    for k in ("width", "layers", "heads", "context"):
        options.extend(["--" + k, str(architecture[k])])
    for extra in args.extra_data:
        options.extend(["--extra-data", str(extra)])
    if architecture["width"] >= 768:
        options.append("--checkpoint-grad")
    reports = {}
    starting_states = {}
    for arm in ("control", "reviewed"):
        out = args.out / arm
        fraction = "0.10" if arm == "reviewed" else "0"
        command = options + ["--out", str(out), "--feedback-fraction", fraction]
        with (args.out / (arm + ".log")).open("w", encoding="utf8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        training = json.loads((out / "training.json").read_bytes())
        reports[arm] = training["history"][-1]["validation"]
        starting_states[arm] = training["starting_state_sha256"]
    if starting_states["control"] != starting_states["reviewed"]:
        raise RuntimeError(
            "Paired arms did not start from identical weights and vocabulary"
        )
    deltas = {}
    for domain, base in reports["control"].items():
        treatment = reports["reviewed"][domain]
        deltas[domain] = dict(
            first_correct=treatment["first_correct"] - base["first_correct"],
            token_ce=treatment["ce"] - base["ce"],
            rows=base["rows"],
        )
    improves = any(d["first_correct"] > 0 or d["token_ce"] < 0 for d in deltas.values())
    eligible = improves and all(
        d["first_correct"] >= 0 and d["token_ce"] <= 0 for d in deltas.values()
    )
    report = dict(
        parent_sha256=sha256(args.parent.read_bytes()).hexdigest(),
        feedback_sha256=sha256(args.feedback.read_bytes()).hexdigest(),
        pairs=len(feedback),
        starting_state_sha256=starting_states["control"],
        comparisons=reports,
        reviewed_minus_control=deltas,
        passed_validation_screen=eligible,
        automatically_deployed=False,
        interpretation="Identical starting weights, seed, optimizer steps and ordinary minibatch draws. Reviewed arm substitutes verified preferences on 10% of updates in expectation. Single seed; compare native geometry and throughput before any release.",
    )
    write_json(args.out / "cycle.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
