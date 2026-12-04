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
    source.add_argument("--example", help="Start an interactive public work order listed by work-orders.")
    run.add_argument(
        "--work-order", choices=["window-1", "window-2"], default="window-1"
    )
    run.add_argument("--context")
    run.add_argument("--reviewer", default="operator")
    run.add_argument("--ahead", type=int, default=2)
    fetch = cmd.add_parser("fetch-hull")
    fetch.add_argument("fixture", choices=["kcs", "napa"])
    inputs = cmd.add_parser("fetch-sources", help="Fetch hash-pinned public engineering inputs used by the cases.")
    inputs.add_argument("keys", nargs="*", help="Manifest keys. Defaults to the source-backed drawings and solids.")
    inputs.add_argument("--all", action="store_true", help="Include supplementary assets such as robot link meshes.")
    cmd.add_parser("cases")
    cmd.add_parser("work-orders", help="List the reproducible CAD work orders.")
    cmd.add_parser("triage")
    compile_cmd = cmd.add_parser("compile-drawing", help="Type-check symbolic drawing requirements and print the IR.")
    compile_cmd.add_argument("--document", required=True, type=Path)
    usage = cmd.add_parser("usage", help="Provider receipt and token-weighted prefix cache measurements.")
    usage.add_argument("--session")
    verify = cmd.add_parser("verify")
    verify.add_argument("--cases", type=Path, help="Read an exported case JSONL file.")
    seed = cmd.add_parser("index-cases", help="Replay published cases and populate local process search.")
    seed.add_argument("--cases", default=ROOT / "examples/verified_cases.jsonl", type=Path)
    kb = cmd.add_parser("search")
    kb.add_argument("query")
    kb.add_argument("--dialect")
    args = parser.parse_args()
    if args.cmd == "work-orders":
        from quality.work_orders import ALL

        emit(sorted(ALL), sys.stdout)
        return
    if args.cmd == "compile-drawing":
        from drawing_compiler import DrawingCompiler, DrawingError

        try:
            emit(DrawingCompiler().compile(json.loads(args.document.read_bytes())).export(), sys.stdout)
        except DrawingError as exc:
            emit(exc.diagnostic, sys.stdout)
            raise SystemExit(1)
        return
    if args.cmd == "fetch-hull":
        from passage_sources import fetch_hull

        emit(fetch_hull(args.fixture), sys.stdout)
        return
    if args.cmd == "fetch-sources":
        from quality.work_orders import ROVER, STEP_ORDERS
        from source_stock import catalog, fetch_source

        sources = catalog()
        keys = sorted(sources) if args.all else args.keys or [*STEP_ORDERS, *ROVER, "gunnerus_transverse", "brushograph_xy"]
        unknown = set(keys) - sources.keys()
        if unknown:
            parser.error("Unknown source keys: " + ", ".join(sorted(unknown)))
        for key in keys:
            emit({"source": key, "path": str(fetch_source(key)), "sha256": sources[key]["sha256"]}, sys.stdout)
        return
    store = CaseStore(args.store)
    if args.cmd == "run":
        if args.example:
            from quality.work_orders import ALL, source as example_source

            if args.example not in ALL:
                parser.error("Unknown public work order. Use work-orders to list supported names.")
            source = example_source(args.example)
            if args.context is not None:
                source.get("document", source)["context"] = args.context
                source.pop("reference_work_order", None)
        elif args.fixture:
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
    elif args.cmd == "index-cases":
        with args.cases.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    emit({"case_id": store.import_case(json.loads(line))}, sys.stdout)
    elif args.cmd == "verify":
        from case_replay import published_certificates, verify_case

        if args.cases:
            published = args.cases.resolve() == (ROOT / "examples/verified_cases.jsonl").resolve()
            seen = set()
            with args.cases.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        record = json.loads(line)
                        if published and record["id"] in seen:
                            raise ValueError("Duplicate case ID in the published collection.")
                        emit(verify_case(record, published=published), sys.stdout)
                        seen.add(record["id"])
            if published and seen != published_certificates()[0].keys():
                raise ValueError("Published cases and registry have different membership.")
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
