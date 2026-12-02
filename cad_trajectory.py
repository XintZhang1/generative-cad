"""Explicit local recording of designer choices and versioned native CAD observations."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

from cad_cpu_loop import observed


def implementation_hash():
    root = Path(__file__).resolve().parent
    digest = sha256()
    for name in (
        "cad_kernel_loop.py",
        "cad_ref_compiler.py",
        "cad_cpu_decode.py",
        "cad_cpu_loop.py",
        "workflow_native_eval.py",
        "workflow_design_fixture.py",
        "workflow_corpus.py",
        "naval_hull.py",
        "naval_piping.py",
        "naval_project.py",
        "naval_acceptance.py",
        "naval_structure.py",
        "naval_build.py",
        "local_topology.py",
    ):
        digest.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return digest.hexdigest()


def snapshot(client, node=None):
    node = client.session.current if node is None else node
    return {
        "revision": node.view.revision,
        "steps": node.steps,
        "kernel_context": client.session.kernel.context(node),
        "bindings_m": {
            "station": node.view.station,
            "diameters": dict(node.view.diameters),
        },
        "observation": observed(node),
        "finished": node.finished,
    }


class SessionJournal:
    def __init__(
        self,
        path,
        checkpoint_sha256,
        adapter_sha256=None,
        fixture=None,
        mode=None,
        feedback_source="unspecified",
    ):
        self.metadata = dict(
            schema="cad-interaction/2",
            session=uuid4().hex,
            checkpoint_sha256=checkpoint_sha256,
            adapter_sha256=adapter_sha256,
            fixture=fixture,
            mode=mode,
            declared_feedback_source=feedback_source,
            native_implementation_sha256=implementation_hash(),
            ocp=version("cadquery-ocp"),
        )
        self.stream = Path(path).open("x", encoding="utf8")
        self.last = None
        self.offers = {}
        self.confirmed = {}
        self.index = 0
        self.origin = monotonic_ns()

    def _write(self, event):
        self.stream.write(json.dumps(event, allow_nan=False) + "\n")
        self.stream.flush()

    def start(self, client):
        if self.last is not None:
            raise ValueError("Session already recorded")
        self.metadata["fixture_inputs_sha256"] = dict(
            getattr(client.session.kernel.scene, "input_hashes", {})
        )
        self.last = snapshot(client)
        self._write(dict(kind="start", **self.metadata, state=self.last))

    def decision_before(self, client, request):
        """Capture the causal parent before a revision can replace the old node map."""
        op = request.get("op")
        if op not in ("next", "choose", "apply", "feedback", "revise"):
            return None
        session = client.session
        with session.lock:
            node = session.current
            ticket = request.get("ticket")
            intent = self.offers.get(ticket, []) if isinstance(ticket, str) else []
            if op == "revise" or (op == "feedback" and "ticket" not in request):
                index = (
                    request.get("step_index") if op == "revise" else len(node.steps) - 1
                )
                if type(index) is not int or not 0 <= index < len(node.steps):
                    return None
                original = self.confirmed.get(
                    (node.view.revision, node.steps[: index + 1])
                )
                replayed = snapshot(client, session.nodes[node.steps[:index]])
                return dict(
                    parent=original["parent"]
                    if original and op == "feedback"
                    else replayed,
                    replayed_parent=replayed,
                    previous_action=node.steps[index],
                    original_decision=original,
                    offered_intents=original["offered_intents"]
                    if original and op == "feedback"
                    else [],
                )
            return dict(
                parent=snapshot(client, node),
                previous_action=None,
                offered_intents=intent,
            )

    def record(self, client, request, result, decision=None):
        current = snapshot(client)
        self.index += 1
        op = request.get("op")
        try:
            json.dumps(request, allow_nan=False)
        except (ValueError, RecursionError):
            request = {
                "op": op if isinstance(op, str) else None,
                "invalid_request": True,
            }
        # A protocol reply is attributable to this request. A speculative child is not a confirmed step.
        event = dict(
            kind="interaction",
            index=self.index,
            elapsed_ns=monotonic_ns() - self.origin,
            request=request,
            result=result,
            before=self.last,
            after=current,
        )
        if decision is not None:
            event["decision"] = decision
        if op == "next" and result.get("status") == "proposal":
            intent = {
                key: request[key] for key in ("role", "priority") if key in request
            }
            if not intent and result.get("role"):
                intent = {"continued_role": result["role"]}
            offered = self.offers.setdefault(result["ticket"], [])
            if intent not in offered:
                offered.append(intent)
        if result.get("status") == "committed":
            node = client.session.current
            if op in ("edit", "revise"):
                keep = len(node.steps) if op == "edit" else len(node.steps) - 1
                self.confirmed = {
                    (node.view.revision, prefix): original
                    for (revision, prefix), original in self.confirmed.items()
                    if revision == self.last["revision"]
                    and len(prefix) <= keep
                    and node.steps[: len(prefix)] == prefix
                }
            if op in ("choose", "apply", "revise") and decision is not None:
                self.confirmed[(node.view.revision, node.steps)] = dict(
                    parent=decision["parent"],
                    offered_intents=decision["offered_intents"],
                    action=node.steps[-1],
                    interaction=self.index,
                )
            self.offers.clear()
        if result.get("status") == "committed" and current["finished"]:
            # This physical witness can be evaluated later with the work order at the decision point.
            kind = "intervention_witness" if op == "edit" else "terminal_witness"
            event[kind] = dict(
                source="native",
                checks=current["observation"]["passed_edits"],
                route=next(
                    (s[1] for s in current["steps"] if s[0] == "OP.locate_crossing"),
                    None,
                ),
            )
        if (
            op == "feedback"
            and "rating" in request
            and result.get("status") not in {"error", "unavailable"}
        ):
            event["explicit_preference"] = dict(
                source=self.metadata["declared_feedback_source"],
                rating=request["rating"],
                target=result,
            )
        self._write(event)
        self.last = current

    def close(self):
        self.stream.close()
