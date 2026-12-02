"""Run paired design briefs through the online generator and measure exported solids."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

from cad_sequence import DIALECT
from scene_benchmark import scenes, score
from scene_generation import dump, generate_scene


def trial(case, root, mode, attempts=3):
    import cadquery as cq

    started = time.monotonic()
    target = root / case["id"]
    target.mkdir(parents=True, exist_ok=True)
    doc = dict(
        dialect=DIALECT,
        units="m",
        history=[],
        context=case["brief"],
        bindings=case["dimensions"],
        quantities=dict.fromkeys(case["dimensions"], "length"),
    )
    run = generate_scene(doc, target, mode, attempts=attempts)
    row = {k: run[k] for k in ("directory", "stop", "model", "mode", "attempts")}
    row["case"] = case["id"]
    row["brief"] = case["brief"]
    row["dimensions_m"] = case["dimensions"]
    if run["stop"] == "executed":
        native = cq.importers.importStep(
            str(Path(run["directory"]) / "predicted.step")
        ).val()
        row["geometry"] = score(case, native)
        program = run["document"]
        row["operations"] = [event["op"] for event in program["history"]]
        row["relations"] = len(program["relations"])
        row["operation_order_sha256"] = sha256(
            json.dumps(row["operations"]).encode()
        ).hexdigest()
    else:
        row["error"] = run.get("error") or run.get("unbound")
    row["elapsed_s"] = round(time.monotonic() - started, 2)
    dump(target / "case_result.json", row)
    print(
        row["case"],
        row["stop"],
        "semantic",
        row.get("geometry", {}).get("passed"),
        "attempts",
        len(row["attempts"]),
        "seconds",
        row["elapsed_s"],
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("assist", "teacher"), default="assist")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--attempts", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--case", action="append", choices=[c["id"] for c in scenes()])
    args = parser.parse_args()
    root = args.out.resolve()
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(
            "--out must be a new directory so previous trial results are preserved."
        )
    cases = [c for c in scenes() if not args.case or c["id"] in args.case]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(
            pool.map(lambda c: trial(c, root, args.mode, args.attempts), cases)
        )
    report = {
        "mode": args.mode,
        "cases": len(cases),
        "executed": sum(r["stop"] == "executed" for r in results),
        "first_attempt_executed": sum(
            bool(r["attempts"]) and r["attempts"][0]["status"] == "executed"
            for r in results
        ),
        "geometry_passed": sum(
            r.get("geometry", {}).get("passed", False) for r in results
        ),
        "results": results,
    }
    dump(root / "summary.json", report)
    print({k: v for k, v in report.items() if k != "results"})


if __name__ == "__main__":
    main()
