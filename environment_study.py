"""Record and score paired public work orders and a symbolic CAD prefix via real stdio MCP."""

import argparse
from concurrent.futures import ProcessPoolExecutor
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


def pinned_digests(folder, manifest):
    reference = json.loads(manifest.read_bytes())
    actual = {
        name: sha256((folder / (name + ".jsonl")).read_bytes()).hexdigest()
        for name, *_ in jobs()
    }
    for run in (reference, reference.get("repeat_same_orders", {})):
        expected = {row["case"]: row["journal_sha256"] for row in run.get("cases", [])}
        if expected == actual:
            return expected
    raise ValueError(
        "Journal hashes do not match a complete batch in the trusted manifest."
    )


def recorded_request(previous, row):
    if "request" in row:
        messages = row["request"]
        added = messages
    else:
        patch = row["request_delta"]
        keep, added = patch["keep"], patch["append"]
        if (
            type(keep) is not int
            or not 0 <= keep <= len(previous)
            or not isinstance(added, list)
        ):
            raise ValueError("Invalid recorded request prefix.")
        messages = previous[:keep] + added
    if (
        not isinstance(messages, list)
        or len(messages) < 2
        or any(
            not isinstance(m, dict)
            or m.get("role") not in {"system", "user", "assistant"}
            or not isinstance(m.get("content"), str)
            for m in added
        )
        or messages[0]["role"] != "system"
        or messages[1]["role"] != "user"
        or messages[-1]["role"] != "user"
    ):
        raise ValueError("Incomplete recorded CAD request.")
    return messages


def score(job, folder, live, expected_digest=None):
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
    digest = sha256(raw).hexdigest()
    if not live and digest != expected_digest:
        raise ValueError(
            "Archived request or receipt differs from the trusted journal."
        )
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines()]
    attempts = [
        r
        for r in rows
        if r["event"] in {"decision", "provider_error", "stale_response"}
    ]
    previous = []
    for attempt in attempts:
        if "request" in attempt or "request_delta" in attempt:
            previous = recorded_request(previous, attempt)
    receipts = [r["receipt"] for r in attempts if "receipt" in r]
    provider_receipts = sum(
        row["receipt"].get(
            "provider_response_received",
            row["event"] in {"decision", "stale_response"}
            or bool(row["receipt"].get("id")),
        )
        for row in attempts
        if "receipt" in row
    )
    if any(
        r["receipt"].get("model") != FAMILY
        or r["receipt"].get("thinking") != "disabled"
        for r in attempts
        if r["event"] == "decision"
    ):
        raise ValueError("Different provider contract in the evidence.")
    requested = [
        r.get("receipt", {}).get(
            "completion_requested",
            True if r["event"] in {"decision", "stale_response"} else None,
        )
        for r in attempts
    ]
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
        "journal_sha256": digest,
        "verified_finish": complete,
        "calls": sum(flag is True for flag in requested),
        "provider_attempts": len(attempts),
        "unknown_call_count": requested.count(None),
        "attempts_without_receipts": len(attempts) - provider_receipts,
        "api_seconds": round(sum(r.get("elapsed_s", 0) for r in receipts), 3),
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
            if action["kind"] == "finish":
                env.finish(state)
            else:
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
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "quality/environment_loop.json",
        help="Trusted live-run report containing the expected journal hashes for replay.",
    )
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not args.replay and any(folder.glob("*.jsonl")):
        parser.error("Use a fresh output directory to preserve recorded calls.")
    expected = pinned_digests(folder, args.manifest) if args.replay else {}
    with ProcessPoolExecutor(2) as pool:
        runs = [
            pool.submit(score, job, folder, not args.replay, expected.get(job[0]))
            for job in jobs()
        ]
        rows = [run.result() for run in runs]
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
