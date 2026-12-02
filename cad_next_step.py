"""Local JSONL next-action session for a civil pipe passage on KCS or NAPA geometry.

Send one object per line, e.g. {"op":"precompute"}, {"op":"wait"},
{"op":"next","role":"ballast"}, then {"op":"choose","ticket":"<returned ticket>"}.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from secrets import token_urlsafe
import sys

import torch

from cad_cpu_loop import branches, compact_runtime, walk
from cad_kernel_loop import CompileFailure, NativePassage, PassageSession
from workflow_design_fixture import load_fixture


def position(node):
    return node.view.revision, node.steps


class LocalNextStep:
    """JSONL calls run serially. One worker builds private branches against a captured node."""

    def __init__(self, engine, session, adapter=None, *, mode="resample"):
        self.engine = engine
        self.session = session
        self.adapter = adapter
        self.mode = mode
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cad-proposals"
        )
        self.jobs = {}
        self.edges = {}
        self.failures = {}
        self.computed = set()
        self.tickets = {}

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

    def state(self):
        node = self.session.current
        return dict(
            revision=node.view.revision,
            depth=len(node.steps),
            finished=node.finished,
            station_m=node.view.station,
            diameters_m=dict(node.view.diameters),
            roles=sorted(self.session.kernel.scene.route_symbols),
            faces=node.faces,
            cylinders=node.cylinders,
            material=dict(node.material),
            passed_edits=list(node.passed_edits),
        )

    def _collect(self, wait=False):
        # An edit retires the entire previous revision. Finishing old jobs never republishes it.
        for key, future in list(self.jobs.items()):
            if not wait and not future.done():
                continue
            del self.jobs[key]
            plans = future.result()
            if key[0] != self.session.current.view.revision:
                continue
            for role, (path, result) in plans.items():
                for parent, child in zip(path, path[1:]):
                    self.edges[(*position(parent), role)] = child
                if (
                    not path[-1].finished
                    and result["events"]
                    and result["events"][-1]["outcome"] == "rejected"
                ):
                    self.failures[(*position(path[-1]), role)] = self._failure(result)
            self.computed.add(key)

    def _precompute(self):
        self._collect()
        base = self.session.current
        key = position(base)
        if base.finished:
            return dict(status="finished")
        if key in self.computed:
            return dict(status="ready")
        if key not in self.jobs:
            self.jobs[key] = self.worker.submit(
                branches, self.engine, self.session, start=base, mode=self.mode
            )
        return dict(status="pending")

    @staticmethod
    def _failure(result):
        diag = next(
            (e["diagnostic"] for e in reversed(result["events"]) if "diagnostic" in e),
            None,
        )
        return dict(
            status="unavailable",
            code="NO_VERIFIED_STEP",
            diagnostic=diag,
            required_edit=result.get("required_edit"),
        )

    def _offer(self, child, role, source):
        token = next((t for t, n in self.tickets.items() if n is child), None)
        if token is None:
            token = token_urlsafe(24)
            self.tickets[token] = child
        return dict(
            status="proposal",
            tokens=list(child.steps[-1]),
            ticket=token,
            role=role,
            selected_service=self._service(child),
            revision=child.view.revision,
            parent_depth=len(child.steps) - 1,
            source=source,
        )

    def _service(self, node):
        crossing = next(
            (s[1] for s in node.steps if s[0] == "OP.locate_crossing"), None
        )
        return next(
            (
                r
                for r, (ref, _) in self.session.kernel.scene.route_symbols.items()
                if ref == crossing
            ),
            None,
        )

    def _rank(self, current, priority):
        if not self.adapter:
            return dict(status="error", code="ADAPTER_REQUIRED")
        if current.steps or priority not in ("trim_transfer", "wash_release"):
            return dict(status="error", code="UNSUPPORTED_STAGE_OR_PRIORITY")
        key = position(current)
        if key not in self.computed:
            self._precompute()
            if key not in self.computed:
                return dict(status="pending")
        options = {}
        for role in sorted(self.session.kernel.scene.route_symbols):
            child = self.edges.get((*key, role))
            if child is not None:
                options.setdefault(child.steps, (role, child))
        if not options:
            return dict(status="unavailable", code="NO_VERIFIED_STEP")
        pairs = list(options.values())
        context = self.session.kernel.context(current)
        context.insert(context.index("KERNEL"), "PRIORITY." + priority)
        scores = self.worker.submit(
            self.adapter.scores,
            self.engine,
            context,
            [list(c.steps[-1]) for _, c in pairs],
        ).result()
        role, child = pairs[max(range(len(scores)), key=scores.__getitem__)]
        return {
            **self._offer(child, role, "precomputed_adapter"),
            "priority": priority,
            "scored_alternatives": len(pairs),
        }

    def _next(self, req):
        self._collect()
        current = self.session.current
        if current.finished:
            return dict(status="finished")
        role = req.get("role")
        if "priority" in req:
            if "role" in req:
                return dict(status="error", code="AMBIGUOUS_INTENT")
            return self._rank(current, req["priority"])
        bindings = self.session.kernel.scene.route_symbols
        if role is None and current.steps:
            role = self._service(current)
        if not isinstance(role, str) or role not in bindings:
            return dict(
                status="error", code="KNOWN_ROLE_REQUIRED", roles=sorted(bindings)
            )
        key = position(current)
        child = self.edges.get((*key, role))
        if child is not None:
            return self._offer(child, role, "precomputed")
        if (*key, role) in self.failures:
            return self.failures[(*key, role)]
        if any(
            revision == key[0] and current.steps[: len(steps)] == steps
            for revision, steps in self.jobs
        ):
            return dict(status="pending")
        # Share the CPU decoder with the single background worker, including foreground misses.
        path, result = self.worker.submit(
            walk, self.engine, self.session, current, role, horizon=1, mode=self.mode
        ).result()
        if len(path) < 2:
            return self._failure(result)
        return self._offer(path[1], role, "generated")

    def _feedback(self, req):
        rating = req.get("rating")
        if rating not in ("accept", "reject", "undo") or not isinstance(
            req.get("note", ""), str
        ):
            return dict(status="error", code="INVALID_FEEDBACK")
        if "ticket" in req:
            token = req["ticket"]
            node = self.tickets.get(token) if isinstance(token, str) else None
            if node is None:
                return dict(status="error", code="UNKNOWN_OR_STALE_TICKET")
            target = "proposal"
        else:
            node = self.session.current
            if not node.steps:
                return dict(status="error", code="NO_FEEDBACK_TARGET")
            target = "committed"
        return dict(
            status="feedback",
            rating=rating,
            target=target,
            tokens=list(node.steps[-1]),
            revision=node.view.revision,
            parent_depth=len(node.steps) - 1,
        )

    def _invalidate_geometry(self):
        for future in self.jobs.values():
            future.cancel()
        self.jobs.clear()
        self.computed.clear()
        self.edges.clear()
        self.failures.clear()

    def handle(self, req):
        if not isinstance(req, dict):
            return dict(status="error", code="EXPECTED_OBJECT")
        op = req.get("op")
        try:
            if op == "state":
                return dict(status="ok", **self.state())
            if op == "precompute":
                return self._precompute()
            if op == "wait":
                self._collect(wait=True)
                return dict(status="ready")
            if op == "next":
                return self._next(req)
            if op == "feedback":
                return self._feedback(req)
            if op == "choose":
                token = req.get("ticket")
                child = self.tickets.get(token) if isinstance(token, str) else None
                if child is None:
                    return dict(status="error", code="UNKNOWN_OR_STALE_TICKET")
                self.session.choose(child)
            elif op == "apply":
                self.session.apply_user_action(req.get("tokens"))
            elif op == "revise":
                self.session.revise_action(req.get("step_index"), req.get("tokens"))
                self._invalidate_geometry()
            elif op == "edit":
                station, diameters = req.get("station_m"), req.get("diameters_m", {})
                if not isinstance(diameters, dict) or (
                    station is None and not diameters
                ):
                    return dict(status="error", code="EXPECTED_GEOMETRY_EDIT")
                values = [*diameters.values(), *([] if station is None else [station])]
                if not all(type(v) in (float, int) and isfinite(v) for v in values):
                    return dict(status="error", code="EXPECTED_FINITE_METRES")
                self.session.edit(station=station, diameters=diameters)
                self._invalidate_geometry()
            elif op == "quit":
                return dict(status="closed")
            else:
                return dict(status="error", code="UNKNOWN_OPERATION")
        except CompileFailure as err:
            return dict(
                status="error", code=err.diagnostic["code"], diagnostic=err.diagnostic
            )
        except (ValueError, OverflowError) as err:
            return dict(status="error", code="INVALID_REQUEST", detail=str(err))
        self.tickets.clear()
        return dict(status="committed", **self.state())


def serve(client, source=sys.stdin, output=sys.stdout, journal=None):
    if journal is not None:
        journal.start(client)
    for line in source:
        try:
            request = json.loads(line)
        except (ValueError, RecursionError):
            result = dict(status="error", code="INVALID_JSON")
        else:
            result = client.handle(request)
            if result["status"] == "feedback":
                result["persisted"] = journal is not None
            if journal is not None and isinstance(request, dict):
                journal.record(client, request, result)
        print(json.dumps(result, allow_nan=False), file=output, flush=True)
        if result["status"] == "closed":
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=("kcs", "napa"), default="kcs")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Local first-action policy trained for commissioning priorities",
    )
    parser.add_argument("--mode", choices=("resample", "repair"), default="resample")
    parser.add_argument(
        "--feedback-source",
        choices=("designer", "test_agent", "unspecified"),
        default="unspecified",
        help="Declared provenance of explicit session ratings",
    )
    parser.add_argument(
        "--journal",
        type=Path,
        help="Record session decisions and observations in a new local JSONL file",
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    engine, digest = compact_runtime(args.checkpoint)
    adapter = None
    adapter_digest = None
    if args.adapter:
        from cad_loop_learning import load_adapter

        adapter = load_adapter(args.adapter, digest)
        with args.adapter.open("rb") as stream:
            adapter_digest = file_digest(stream, "sha256").hexdigest()
    client = LocalNextStep(
        engine,
        PassageSession(NativePassage(load_fixture(args.fixture))),
        adapter,
        mode=args.mode,
    )
    journal = None
    try:
        if args.journal:
            from cad_trajectory import SessionJournal

            journal = SessionJournal(
                args.journal,
                digest,
                adapter_sha256=adapter_digest,
                feedback_source=args.feedback_source,
                fixture=args.fixture,
                mode=args.mode,
            )
        serve(client, journal=journal)
    finally:
        client.close()
        if journal is not None:
            journal.close()


if __name__ == "__main__":
    main()
