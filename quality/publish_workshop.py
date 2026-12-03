"""Publish one independently replayed revision per work order and account for every measured attempt."""
import argparse
from collections import Counter
import json
from pathlib import Path

from cache_usage import usage_report
from case_replay import source_signature, verify_case
from case_store import CaseStore
from environment_trace import encode
from quality.work_orders import ALL, ROOT, certify


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def receipt_rows(case):
    for step in [*case["events"], case["finish"]]:
        for row in step.get("rounds", ()):
            receipt = row.get("receipt")
            if not receipt:
                continue
            yield {"purpose": receipt["purpose"], "api_id": receipt["id"],
                   "request_sha256": row["request_sha256"], "wire_sha256": receipt.get("wire_sha256"),
                   "elapsed_s": receipt["elapsed_s"], "cache_hit_tokens": receipt.get("prompt_cache_hit_tokens"),
                   "cache_miss_tokens": receipt.get("prompt_cache_miss_tokens"),
                   "completion_tokens": receipt.get("completion_tokens")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--store", type=Path, default=ROOT / ".cad/design.sqlite3")
    args = parser.parse_args()
    files = (ROOT / "examples/verified_cases.jsonl", ROOT / "quality/live_checks.json")
    previous = [json.loads(line) for line in files[0].read_text("utf8").splitlines()]
    report = json.loads(files[1].read_bytes())
    runs = [json.loads(line) for p in args.logs for line in p.read_text("utf8").splitlines() if line.strip()]
    runs.sort(key=lambda r: r["started_utc"])
    if len({r["session"] for r in runs}) != len(runs):
        raise ValueError("A physical session was listed twice.")
    store = CaseStore(args.store)
    records = {r["id"]: r for r in store.cases()}
    picked, evidence, attempts, all_calls = {}, {}, [], []
    for run in runs:
        name = run["work_order"]
        if name not in ALL:
            raise ValueError(f"Unknown work order {name}")
        calls = run["calls"]
        all_calls.extend(calls)
        attempts.append({"work_order": name, "session": run["session"], "started_utc": run["started_utc"],
                         "status": run["status"], "elapsed_s": round(run["elapsed_s"], 3),
                         "case_id": run.get("case_id"), "checks": run["checks"], "detail": run.get("detail"),
                         "usage": usage_report(calls)["total"]})
        if run["status"] == "accepted":
            picked[name] = run
    for name, run in picked.items():
        case = records[run["case_id"]]
        case["certification"] = certify(name, case, case["proof"])
        checked = verify_case(case)
        evidence[name] = {"work_order": name, "case_id": case["id"], "build": case["build"],
                          "calls": list(receipt_rows(case)), "finish": case["proof"],
                          "ready_when_requested": [v["ready"] for v in run["decisions"]],
                          "reviewer": case["source"]["reviewer"], "certificate": case["certification"],
                          "reference_source_sha256": source_signature(case["source"]),
                          "accepted_steps": checked["accepted_steps"]}
        print(name, checked["accepted_steps"], case["id"][:12], flush=True)

    superseded = {r["case_id"] for r in report["runs"] if r["work_order"] in picked}
    all_cases = [c for c in previous if c["id"] not in superseded] + [records[r["case_id"]] for r in picked.values()]
    report["runs"] = [r for r in report["runs"] if r["work_order"] not in picked] + list(evidence.values())
    report["review"] = "Each run records its reviewer. Research work orders include a separately recomputable drawing certificate."
    files[0].write_text("".join(encode(c)+"\n" for c in all_cases), encoding="utf8", newline="\n")
    write_json(files[1], report)
    measurements = {"schema": "cad-workshop/1", "outcomes": dict(Counter(r["status"] for r in runs)),
                    "distinct_work_orders": len({r["work_order"] for r in runs}), "admitted_work_orders": len(picked),
                    "usage": usage_report(all_calls), "attempts": attempts}
    write_json(ROOT / "quality/workshop_report.json", measurements)
    print("Published", len(all_cases), "verified cases.", flush=True)


if __name__ == "__main__":
    main()
