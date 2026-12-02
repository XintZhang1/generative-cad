"""Local JSONL next-action session for a civil pipe passage on KCS or NAPA geometry.

Send one object per line, e.g. {"op":"precompute"}, {"op":"wait"},
{"op":"next","role":"ballast"}, then {"op":"choose","ticket":"<returned ticket>"}.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from secrets import token_urlsafe
import sys

import torch

from cad_cpu_loop import branches, compact_runtime, walk
from cad_kernel_loop import CompileFailure, NativePassage, Node, PassageSession
from workflow_design_fixture import load_fixture


def position(node):
    return node.view.revision, node.steps


def action_key(tokens):
    if tokens[:2] == ("OP.derive_bore", "REL.sum"):
        return (*tokens[:2], *sorted(tokens[2:]))
    return tokens


@dataclass(frozen=True)
class EligibleStep:
    child: Node
    role: str
    source: str
    terminal: bool


class LocalNextStep:
    """JSONL calls run serially. One worker builds private branches against a captured node."""

    def __init__(self, engine, session, adapter=None, *, mode="resample", propose=walk):
        self.engine = engine
        self.session = session
        self.adapter = adapter
        self.mode = mode
        self.propose = propose
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cad-proposals"
        )
        self.jobs = {}
        self.edges = {}
        self.verified_edges = {}
        self.priority_roles = {}
        self.declined = {}
        self.replacements = {}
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
                complete = (
                    path[-1].finished
                    and bool(path[-1].passed_edits)
                    and result["selected_service"] == role
                )
                self._publish_edges(path, role, complete)
                if (
                    not path[-1].finished
                    and result["events"]
                    and result["events"][-1]["outcome"] == "rejected"
                ):
                    self.failures[(*position(path[-1]), role)] = self._failure(result)
            self.computed.add(key)

    def _publish_edges(self, path, role, complete):
        for parent, child in zip(path, path[1:]):
            if not self._matches(child, role):
                continue
            edge = (*position(parent), role)
            declined = action_key(child.steps[-1]) in self.declined.get(edge, ())
            if not declined:
                self.edges[edge] = child
            if complete:
                if declined:
                    # Keep the service visible to the intent scorer without superseding a live alternative.
                    # _resolve_role checks the declined set before proposing a step.
                    self.verified_edges.setdefault(edge, child)
                else:
                    self.verified_edges[edge] = child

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

    def _offer(self, candidate):
        child, role = candidate.child, candidate.role
        token = next((t for t, (n, _) in self.tickets.items() if n is child), None)
        if token is None:
            token = token_urlsafe(24)
            self.tickets[token] = (child, role)
        return dict(
            status="proposal",
            tokens=list(child.steps[-1]),
            ticket=token,
            role=role,
            selected_service=self._service(child),
            revision=child.view.revision,
            parent_depth=len(child.steps) - 1,
            source=candidate.source,
            verification="complete_native_suffix"
            if candidate.terminal
            else "native_next_step",
        )

    def _service(self, node):
        crossing = next(
            (s[1] for s in node.steps if s[0] == "OP.locate_crossing"), None
        )
        bindings = self.session.kernel.scene.route_symbols
        if crossing is None:
            bore = next(
                (s for s in node.steps if s[:2] == ("OP.derive_bore", "REL.sum")), ()
            )
            return next(
                (
                    r
                    for r, (_, od) in bindings.items()
                    if bore
                    and sorted(bore[2:])
                    == sorted((od, self.session.kernel.scene.allowance_symbol))
                ),
                None,
            )
        return next(
            (r for r, (ref, _) in bindings.items() if ref == crossing),
            None,
        )

    def _matches(self, node, role):
        if self._service(node) != role:
            return False
        _, od = self.session.kernel.scene.route_symbols[role]
        return all(
            sorted(s[2:]) == sorted((od, self.session.kernel.scene.allowance_symbol))
            for s in node.steps
            if s[:2] == ("OP.derive_bore", "REL.sum")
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
        original = {}
        for role in sorted(self.session.kernel.scene.route_symbols):
            child = self.verified_edges.get((*key, role))
            if child is not None:
                original[role] = child
        if not original:
            return dict(status="unavailable", code="NO_VERIFIED_STEP")
        context = self.session.kernel.context(current)
        context.insert(context.index("KERNEL"), "PRIORITY." + priority)
        intent = (*key, priority)
        role = self.priority_roles.get(intent)
        if role is None and any(self.declined.get((*key, r)) for r in original):
            # A direct role query can reject a step before this work order was first requested.
            # Recover the original service decision independently of final action scoring.
            role = (
                next(iter(original))
                if len(original) == 1
                else self._best_role(context, original)
            )
            self.priority_roles[intent] = role
        outcomes = {r: self._resolve_role(current, r, terminal=True) for r in original}
        eligible = {
            r: c
            for r, c in outcomes.items()
            if isinstance(c, EligibleStep) and (role is None or role == r)
        }
        if not eligible:
            failure = outcomes.get(
                role, {"status": "unavailable", "code": "NO_VERIFIED_STEP"}
            )
            return {
                **failure,
                "priority": priority,
                "intent_role": role,
                "scored_alternatives": 0,
            }
        chosen = self._best_role(context, {r: c.child for r, c in eligible.items()})
        self.priority_roles[intent] = chosen
        return {
            **self._offer(eligible[chosen]),
            "priority": priority,
            "intent_role": chosen,
            "scored_alternatives": len(eligible),
        }

    def _best_role(self, context, nodes):
        roles = list(nodes)
        actions = [list(nodes[r].steps[-1]) for r in roles]
        scores = self.worker.submit(
            self.adapter.scores, self.engine, context, actions
        ).result()
        if len(scores) != len(roles) or not all(isfinite(v) for v in scores):
            raise ValueError("Expected one finite score per candidate")
        return roles[max(range(len(scores)), key=scores.__getitem__)]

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
        result = self._resolve_role(current, role)
        return self._offer(result) if isinstance(result, EligibleStep) else result

    def _resolve_role(self, current, role, terminal=False):
        key = position(current)
        edge = (*key, role)
        excluded = self.declined.get(edge, set())
        child = (self.verified_edges if terminal else self.edges).get(edge)
        if child is not None and action_key(child.steps[-1]) not in excluded:
            return EligibleStep(
                child,
                role,
                "precomputed_adapter" if terminal else "precomputed",
                terminal,
            )
        trial_key = (edge, terminal)
        if trial_key in self.replacements:
            child = self.replacements[trial_key]
            if child is not None:
                return EligibleStep(child, role, "verified_alternative", terminal)
            return dict(
                status="unavailable", code="NO_ALTERNATIVE_IN_BUDGET", role=role
            )
        if not excluded and edge in self.failures:
            return self.failures[edge]
        if any(
            revision == key[0] and current.steps[: len(steps)] == steps
            for revision, steps in self.jobs
        ):
            return dict(status="pending")
        # Share the CPU decoder with the single background worker, including foreground misses.
        for draw in range(4):
            alternate = bool(excluded) or draw > 0
            opts = (
                dict(
                    seed=104729 * (len(excluded) + 1) + draw,
                    temperature=1.2,
                    attempts=1,
                )
                if alternate
                else {}
            )
            path, result = self.worker.submit(
                self.propose,
                self.engine,
                self.session,
                current,
                role,
                horizon=1,
                mode=self.mode,
                **opts,
            ).result()
            if len(path) < 2:
                if result.get("required_edit") or not alternate:
                    return self._failure(result)
                continue
            child = path[1]
            if (
                not self._matches(child, role)
                or action_key(child.steps[-1]) in excluded
            ):
                continue
            if terminal:
                tail, result = self.worker.submit(
                    self.propose,
                    self.engine,
                    self.session,
                    child,
                    role,
                    horizon=5,
                    mode=self.mode,
                ).result()
                if not (
                    tail[-1].finished
                    and tail[-1].passed_edits
                    and result["selected_service"] == role
                ):
                    continue
                self._publish_edges(tail, role, complete=True)
                self.edges[edge] = child
            if alternate:
                self.replacements[trial_key] = child
            return EligibleStep(
                child,
                role,
                "verified_alternative" if alternate else "generated",
                terminal,
            )
        self.replacements[trial_key] = None
        return dict(status="unavailable", code="NO_ALTERNATIVE_IN_BUDGET", role=role)

    def _feedback(self, req):
        rating = req.get("rating")
        if rating not in ("accept", "reject", "undo") or not isinstance(
            req.get("note", ""), str
        ):
            return dict(status="error", code="INVALID_FEEDBACK")
        if "ticket" in req:
            token = req["ticket"]
            offer = self.tickets.get(token) if isinstance(token, str) else None
            if offer is None:
                return dict(status="error", code="UNKNOWN_OR_STALE_TICKET")
            node, role = offer
            target = "proposal"
            if rating == "reject":
                edge = (*position(self.session.current), role)
                rejected = action_key(node.steps[-1])
                self.declined.setdefault(edge, set()).add(rejected)
                for t, (n, r) in list(self.tickets.items()):
                    if r == role and action_key(n.steps[-1]) == rejected:
                        del self.tickets[t]
                self.replacements.pop((edge, True), None)
                self.replacements.pop((edge, False), None)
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
        self.verified_edges.clear()
        self.priority_roles.clear()
        self.declined.clear()
        self.replacements.clear()
        self.failures.clear()

    def handle(self, req):
        if not isinstance(req, dict):
            return dict(status="error", code="EXPECTED_OBJECT")
        op = req.get("op")
        try:
            if op in ("apply", "revise", "edit") and "expected" in req:
                expected = req["expected"]
                current = self.session.current
                if (
                    not isinstance(expected, dict)
                    or expected.get("revision") != current.view.revision
                    or type(expected.get("depth")) is not int
                    or expected["depth"] != len(current.steps)
                ):
                    return dict(
                        status="error",
                        code="STATE_CONFLICT",
                        revision=current.view.revision,
                        depth=len(current.steps),
                    )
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
                offer = self.tickets.get(token) if isinstance(token, str) else None
                if offer is None:
                    return dict(status="error", code="UNKNOWN_OR_STALE_TICKET")
                self.session.choose(offer[0])
            elif op == "apply":
                if "ticket" in req and (
                    not isinstance(req["ticket"], str)
                    or req["ticket"] not in self.tickets
                ):
                    return dict(status="error", code="UNKNOWN_OR_STALE_TICKET")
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
            decision = (
                journal.decision_before(client, request)
                if journal is not None and isinstance(request, dict)
                else None
            )
            result = client.handle(request)
            if result["status"] == "feedback":
                result["persisted"] = journal is not None
            if journal is not None and isinstance(request, dict):
                journal.record(client, request, result, decision)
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
