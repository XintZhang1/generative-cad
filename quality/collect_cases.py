"""Run public work orders through the ordinary session and independently review the result."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from cad_session import DesignSession
from case_store import CaseStore
from quality.work_orders import ALL, ROOT, drawing_check, mounting_stock_check, source


def collect(name, store):
    started = perf_counter()
    run = {"work_order": name, "started_utc": datetime.now(timezone.utc).isoformat(),
           "decisions": [], "checks": [], "status": "unfinished"}
    session = None
    try:
        session = DesignSession(source(name), store)
        run["session"] = session.id
        decisions = []
        retries = rejections = 0
        for _ in range(18):
            wait = perf_counter()
            step = session.next(240)
            delay = perf_counter() - wait
            if step["status"] != "verified":
                run["checks"].append(step)
                if (step["status"] == "round_limit" or step["status"] == "provider_error"
                        and ("JSON" in step.get("error", "") or "HTTP 429" in step.get("error", ""))) and retries < 2:
                    retries += 1
                    session.retry()
                    continue
                run["status"] = step["status"]
                break
            action = step["decision"]
            run["decisions"].append({"action": action, "ready": step["ready_when_requested"], "wait_s": delay})
            note = mounting_stock_check(name, step["checked"], decisions, action)
            if note:
                run["checks"].append({"designer_rejected": note})
                if rejections >= 3:
                    run["status"] = "drawing_failed"
                    break
                session.reject(step["ticket"], note)
                rejections += 1
                continue
            if action["kind"] == "finish":
                checks = drawing_check(name, decisions, step["checked"])
                run["checks"].append(checks)
                if not all(checks.values()):
                    if rejections >= 2:
                        run["status"] = "drawing_failed"
                        break
                    rejections += 1
                    note = "The independent drawing inspection failed: " + ", ".join(k for k, ok in checks.items() if not ok)
                    session.reject(step["ticket"], note + ". Recheck the requested dimensions, features and unaffected stock.")
                    continue
                admitted = session.accept(step["ticket"])
                run["case_id"] = admitted["case_id"]
                run["status"] = "accepted" if run["case_id"] else "no_effective_decision"
                break
            session.accept(step["ticket"])
            decisions.append(action)
        else:
            run["status"] = "decision_limit"
    except Exception as exc:
        run.update(status="error", detail=f"{type(exc).__name__}: {exc}")
    finally:
        if session is not None:
            run["stop"] = session.stop()
            # The editor can close immediately. For a measurement run, wait for the physical receipt.
            session.transport.thread.join(timeout=440)
            run["calls"] = store.provider_calls(session.id)
    run["elapsed_s"] = perf_counter() - started
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", nargs="+", choices=ALL)
    parser.add_argument("--store", type=Path, default=ROOT / ".cad/design.sqlite3")
    parser.add_argument("--log", type=Path, required=True, help="Append all outcomes, including incomplete sessions.")
    args = parser.parse_args()
    store = CaseStore(args.store)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    for name in args.orders:
        run = collect(name, store)
        with args.log.open("a", encoding="utf8") as out:
            out.write(json.dumps(run, ensure_ascii=False, allow_nan=False) + "\n")
        print(name, run["status"], len(run["decisions"]), len(run.get("calls", [])), run.get("detail", ""), flush=True)


if __name__ == "__main__":
    main()
