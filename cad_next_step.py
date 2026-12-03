"""Interactive JSONL endpoint for the DeepSeek CAD environment."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

from cad_decision_loop import DecisionLoop
from evidence import ROOT
from sequence_runtime import SequenceService, step_budget


def serve(loop, source, output):
    for line in source:
        try:
            request = json.loads(line)
            op = request["op"]
            if op == "observe":
                response = loop.observe()
            elif op == "suggest":
                response = loop.suggest()
            elif op == "accept":
                response = loop.accept(request["ticket"])
            elif op == "reject":
                response = loop.reject(request["ticket"], request["note"])
            elif op == "edit":
                response = loop.edit(request["changes"], request.get("note", ""))
            elif op == "close":
                break
            else:
                raise ValueError("Unknown interaction command.")
        except (ValueError, TypeError, KeyError) as exc:
            response = {"status": "error", "error": str(exc)}
        print(json.dumps(response, ensure_ascii=False), file=output, flush=True)


def add_source(parser):
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--document", type=Path)
    choice.add_argument("--fixture", choices=("kcs", "napa"))
    parser.add_argument("--context")
    parser.add_argument(
        "--work-order", choices=("window-1", "window-2"), default="window-1"
    )
    parser.add_argument(
        "--mode", choices=("assist", "teacher", "local"), default="assist"
    )


def open_environment(args):
    if args.fixture:
        from passage_environment import PassageEnvironment
        from workflow_design_fixture import load_fixture

        fixture = load_fixture(args.fixture)
        task = next(b["task"] for b in fixture.briefs() if b["id"] == args.work_order)
        return PassageEnvironment(args.fixture, args.context or " ".join(task.values()))
    else:
        from cad_studio import load_bytes

        path = args.document or ROOT / "examples" / "flanged_sleeve.json"
        service = SequenceService()
        doc = load_bytes(path.read_bytes(), path.suffix, service.evidence.home)
        if args.context is not None:
            doc["context"] = args.context
        return service.environment(doc, args.mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source(parser)
    parser.add_argument(
        "--local-checkpoint",
        type=Path,
        help="Use the experimental local environment-trace decoder.",
    )
    parser.add_argument(
        "--mcp", action="store_true", help="Use a private local stdio MCP CAD server."
    )
    parser.add_argument("--journal", type=Path)
    parser.add_argument(
        "--rollout",
        type=int,
        metavar="MAX",
        help="Run a speculative replay and print the trace.",
    )
    args = parser.parse_args()
    provider = None
    decision_mode = args.mode
    if args.local_checkpoint:
        from local_trace_decoder import LocalTraceDecoder

        provider = LocalTraceDecoder(args.local_checkpoint)
        args.mode = (
            "local"  # The CAD stage loader must stay offline in this comparison.
        )
    if args.mcp:
        from cad_mcp import connect

        environment = connect(args)
    else:
        environment = nullcontext(open_environment(args))
    if args.journal:
        args.journal.parent.mkdir(parents=True, exist_ok=True)
    with (
        environment as env,
        (
            args.journal.open("x", encoding="utf8") if args.journal else nullcontext()
        ) as stream,
    ):

        def record(event):
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

        loop = DecisionLoop(
            env, provider, mode=decision_mode, journal=record if stream else None
        )
        if args.rollout is None:
            serve(loop, sys.stdin, sys.stdout)
            return 0
        budget = step_budget(args.rollout)
        for index in range(budget + 1):
            row = loop.suggest(allow_edits=index < budget)
            if row["status"] == "edit_limit":
                break
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if row["status"] != "verified":
                return 0 if row["status"] in {"observed", "needs_designer"} else 1
            loop.accept(row["ticket"], actor="speculative_rollout")
            if loop.closed:
                return 0
        print(json.dumps({"status": "user_limit", "revision": loop.revision}))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
