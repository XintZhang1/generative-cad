"""Record and score paired public work orders and a symbolic CAD prefix via real stdio MCP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from deepseek_api import FAMILY
from evidence import ROOT
from scene_generation import dump
from workflow_design_fixture import WORK_ORDERS, load_fixture


def jobs():
    for name, orders in WORK_ORDERS.items():
        for order, _, expected in orders:
            yield (
                f"{name}-{order}",
                ["--fixture", name, "--work-order", order],
                name,
                expected,
            )
    yield (
        "sleeve",
        ["--document", str(ROOT / "examples/bicycle_pivot_sleeve.json")],
        None,
        None,
    )


def score(job, folder, live):
    key, args, fixture, expected = job
    path = folder / (key + ".jsonl")
    if live:
        with (folder / (key + ".log")).open("xb") as stream:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cad_next_step.py"),
                    "--mcp",
                    *args,
                    "--rollout",
                    "8",
                    "--journal",
                    str(path),
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
        if not path.exists():
            raise RuntimeError(
                f"CAD MCP worker failed before opening {key} ({proc.returncode})."
            )
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines()]
    decisions = [r for r in rows if r["event"] == "decision"]
    receipts = [r["receipt"] for r in decisions]
    if any(r["model"] != FAMILY or r["thinking"] != "disabled" for r in receipts):
        raise ValueError("Different provider contract in the evidence.")
    accepted = [r["decision"] for r in rows if r["event"] == "accepted"]
    complete = bool(accepted and accepted[-1]["kind"] == "finish")
    measured = [
        r
        for r in receipts
        if {"prompt_cache_hit_tokens", "prompt_cache_miss_tokens"} <= r.keys()
    ]
    free = [
        r["detail"]["code"]
        for r in rows
        if r["event"] == "feedback" and "code" in r["detail"]
    ]
    result = {
        "case": key,
        "journal_sha256": sha256(raw).hexdigest(),
        "verified_finish": complete,
        "calls": len(receipts),
        "api_seconds": round(sum(r["elapsed_s"] for r in receipts), 3),
        "cache_measured_calls": len(measured),
        "prompt_cache_hit_tokens": sum(r["prompt_cache_hit_tokens"] for r in measured),
        "prompt_cache_miss_tokens": sum(
            r["prompt_cache_miss_tokens"] for r in measured
        ),
        "feedback_codes": free,
    }
    if fixture:
        setup = load_fixture(fixture)
        frames = [
            a["tokens"] if a["kind"] == "passage" else ["OP.FINISH"] for a in accepted
        ]
        result["operations"] = frames
        role = setup.roles.get(frames[0][1]) if frames and len(frames[0]) > 1 else None
        result.update(
            selected_service=role,
            expected_service=expected,
            correct_work_order=role == expected,
        )
        proof = (
            setup.verify_sequence([{"tokens": t, "ended": True} for t in frames])
            if complete
            else {}
        )
        result.update(
            independent_native=proof.get("status"),
            passed=complete and role == expected and proof.get("status") == "pass",
        )
    else:
        from cad_environment import CadEnvironment

        env = CadEnvironment(
            json.loads((ROOT / "examples/bicycle_pivot_sleeve.json").read_bytes())
        )
        state = env.initial
        for action in accepted:
            if action["kind"] != "finish":
                state = env.apply(state, action)
        result.update(
            operations=accepted,
            through_bore=state.bore,
            cae=state.cae,
            passed=complete
            and state.bore["status"] == "verified"
            and state.cae["status"] == "within_limit",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not args.replay and any(folder.glob("*.jsonl")):
        parser.error("Use a fresh output directory to preserve recorded calls.")
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda j: score(j, folder, not args.replay), jobs()))
    hit = sum(r["prompt_cache_hit_tokens"] for r in rows)
    miss = sum(r["prompt_cache_miss_tokens"] for r in rows)
    report = {
        "model": FAMILY,
        "thinking": "disabled",
        "transport": "MCP stdio",
        "passed": sum(r["passed"] for r in rows),
        "cases": rows,
        "cache_hit_tokens": hit,
        "cache_miss_tokens": miss,
        "cache_hit_fraction": hit / (hit + miss) if hit + miss else None,
    }
    dump(folder / "report.json", report)
    print(f"{report['passed']}/{len(rows)} passed, cache tokens hit={hit} miss={miss}")
    return int(report["passed"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
