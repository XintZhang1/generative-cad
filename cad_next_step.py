"""DeepSeek V4.1 Flash CAD session and local evidence queries."""

import argparse
import json
from pathlib import Path
import sys

from cad_session import DesignSession
from case_store import CaseStore
from history import DesignError


ROOT = Path(__file__).resolve().parent
DEFAULT_STORE = ROOT / ".cad" / "design.sqlite3"


def emit(row, output):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=output, flush=True)


def serve(session, source, output):
    try:
        for line in source:
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("Supply one JSON object per line.")
                op = req["op"]
                if op in ("next", "suggest"):
                    result = session.next(req.get("wait_s", 0))
                elif op == "accept":
                    result = session.accept(req["ticket"])
                elif op == "reject":
                    result = session.reject(req["ticket"], req["note"])
                elif op == "edit":
                    result = session.edit(req["changes"], req.get("note", ""))
                elif op == "observe":
                    result = session.observe()
                elif op == "retry":
                    result = session.retry()
                elif op in ("stop", "close"):
                    emit(session.stop(), output)
                    return
                else:
                    raise DesignError("Unknown session operation.")
            except (ValueError, KeyError, RuntimeError, TypeError) as exc:
                result = {"status": "error", "error": str(exc)}
            emit(result, output)
    finally:
        session.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=DEFAULT_STORE, type=Path)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    run = cmd.add_parser("run")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--document", type=Path)
    source.add_argument("--fixture", choices=["kcs", "napa"])
    run.add_argument(
        "--work-order", choices=["window-1", "window-2"], default="window-1"
    )
    run.add_argument("--context")
    run.add_argument("--reviewer", default="operator")
    run.add_argument("--ahead", type=int, default=2)
    fetch = cmd.add_parser("fetch-hull")
    fetch.add_argument("fixture", choices=["kcs", "napa"])
    cmd.add_parser("cases")
    cmd.add_parser("triage")
    usage = cmd.add_parser("usage", help="Provider receipt and token-weighted prefix cache measurements.")
    usage.add_argument("--session")
    verify = cmd.add_parser("verify")
    verify.add_argument("--cases", type=Path, help="Read an exported case JSONL file.")
    kb = cmd.add_parser("search")
    kb.add_argument("query")
    kb.add_argument("--dialect")
    args = parser.parse_args()
    if args.cmd == "fetch-hull":
        from passage_sources import fetch_hull

        emit(fetch_hull(args.fixture), sys.stdout)
        return
    store = CaseStore(args.store)
    if args.cmd == "run":
        if args.fixture:
            from passage_sources import task_for

            context = (
                args.context
                if args.context is not None
                else task_for(args.fixture, args.work_order)
            )
            source = {
                "fixture": args.fixture,
                "context": context,
                "work_order": args.work_order,
            }
        else:
            path = args.document or ROOT / "examples/bicycle_pivot_sleeve.json"
            doc = json.loads(path.read_bytes())
            if args.context is not None:
                if isinstance(doc, list):
                    doc = {"units": "mm", "history": doc}
                doc["context"] = args.context
            source = {"document": doc}
        session = DesignSession(
            {**source, "reviewer": args.reviewer}, store, ahead=args.ahead
        )
        serve(session, sys.stdin, sys.stdout)
    elif args.cmd == "usage":
        from cache_usage import usage_report

        emit(usage_report(store.provider_calls(args.session)), sys.stdout)
    elif args.cmd == "verify":
        from case_replay import verify_case

        if args.cases:
            with args.cases.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        emit(verify_case(json.loads(line)), sys.stdout)
        else:
            for record in store.cases():
                emit(verify_case(record), sys.stdout)
    else:
        records = (
            store.cases()
            if args.cmd == "cases"
            else store.triage()
            if args.cmd == "triage"
            else store.search(args.query, args.dialect)
        )
        for record in records:
            emit(record, sys.stdout)


if __name__ == "__main__":
    main()
