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
        "naval_acceptance.py",
        "naval_structure.py",
        "naval_build.py",
        "local_topology.py",
    ):
        digest.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return digest.hexdigest()


def snapshot(client):
    node = client.session.current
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
            schema="cad-interaction/1",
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
        self.index = 0
        self.origin = monotonic_ns()

    def _write(self, event):
        self.stream.write(json.dumps(event, allow_nan=False) + "\n")
        self.stream.flush()

    def start(self, client):
        if self.last is not None:
            raise ValueError("Session already recorded")
        self.last = snapshot(client)
        self._write(dict(kind="start", **self.metadata, state=self.last))

    def record(self, client, request, result):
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
        if result.get("status") == "committed" and current["finished"]:
            # This physical witness can be evaluated later with the work order at the decision point.
            event["terminal_witness"] = dict(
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
