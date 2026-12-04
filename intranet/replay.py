"""Audit an archived model transcript and replay its committed native geometry offline."""

import json
from copy import deepcopy

from environment_codec import authored_frame, digest, pending, wire_messages
from .chat_types import ProviderTurn, parse_decision
from .session import EngineeringSession


def audit(trace):
    messages = trace["messages"]
    receipts = iter(r for r in trace["receipts"] if not r.get("superseded") and not r.get("incomplete"))
    for i, msg in enumerate(messages):
        if msg["role"] != "user":
            continue
        r = json.loads(msg["content"])
        if r["event"] != "encode_request":
            continue
        parent, events = pending(messages[:i])
        enc, control, decision = messages[i+1:i+4]
        fact = json.loads(control["content"])
        if enc["role"] != "assistant" or control["role"] != "user" or decision["role"] != "assistant":
            raise ValueError("Invalid transcript roles")
        evidence = digest(events)
        record = json.loads(authored_frame(r["revision"], parent, evidence, enc["content"])["content"])
        if (r["evidence"] != evidence or r["parent"] != parent or
            any(record[k] != fact.get(k) for k in ("revision", "parent", "event", "evidence", "link"))):
            raise ValueError("Environment evidence link mismatch")
        for purpose, end in (("environment_encoding", i+1), ("decision", i+3)):
            receipt = next(receipts, {})
            if receipt.get("purpose") != purpose or receipt.get("wire_sha256") != digest(wire_messages(messages[:end])):
                raise ValueError("Provider input digest mismatch")
    if next(receipts, None) is not None or digest(trace["history"]) != trace["history_digest"]:
        raise ValueError("Unmatched receipt or history")


class RecordedRounds:
    def __init__(self, messages):
        self.rounds = iter((messages[i+1]["content"], messages[i+3]["content"])
                           for i,m in enumerate(messages) if m["role"] == "user" and
                           json.loads(m["content"])["event"] == "encode_request")

    def encode_feedback(self, messages):
        self.encoding, self.decision = next(self.rounds)
        return ProviderTurn(None, self.encoding, {})

    def generate_turn(self, task, messages):
        return ProviderTurn(parse_decision(self.decision), self.decision, {})


def replay(trace, geometry, verify, *, solver=None):
    audit(trace)
    rows = trace["messages"]
    job = json.loads(rows[1]["content"])["document"]
    session = EngineeringSession(RecordedRounds(rows), geometry, job, solver=solver, verify=verify)
    offered = None
    try:
        for msg in rows[2:]:
            if msg["role"] != "user":
                continue
            data = json.loads(msg["content"])
            event = data["event"]
            if event == "encode_request":
                offered = session.next()
            elif event == "designer_edit":
                update = session.edit(data["instruction"], bindings=data["bindings_m"], define=data.get("define", False))
                if update["discarded"] != data["discarded"]:
                    raise ValueError("Speculative suffix mismatch")
                offered = None
            elif event in ("accepted", "finished", "rejected"):
                if not offered:
                    offered = session.next()
                if offered.get("status") == "proposed":
                    if offered["next"] != data["instruction"]:
                        raise ValueError("Next instruction differs from the recorded offer")
                    outcome = session.accept(offered["ticket"])
                else:
                    outcome = offered
                offered = None
                expected = {"accepted":"accepted","finished":"complete","rejected":"rejected"}[event]
                if outcome["status"] != expected or outcome["revision"] != data["revision"]:
                    raise ValueError("Replay outcome mismatch")
                if event == "rejected" and outcome["code"] != data["result"]["code"]:
                    raise ValueError("Replay diagnostic mismatch")
        if trace["history"] != session.history or not session.finished or session.finished["parts"] != trace["result"]["parts"]:
            raise ValueError("Geometry history or selected outputs differ")
        return deepcopy(session.finished)
    finally:
        session.close()
