"""Shared wire contract for a single decision or several alternatives at one CAD revision."""

import json
from dataclasses import dataclass
from environment_codec import authored_frame, decision_input, feedback_request
from environment_trace import encode, frame
from .compiler import Rejection


@dataclass
class PlanningInput:
    revision: int
    request: list
    parent: str | None
    evidence: str
    events: list
    contract: dict
    budget: int

    def check_size(self, messages):
        if sum(len(m["content"].encode()) for m in messages) > self.budget:
            raise Rejection("CONTEXT_BUDGET", "model context exceeds the site budget")

    def decisions(self, code, direction=None):
        memory = authored_frame(self.revision, self.parent, self.evidence, code)
        messages = decision_input(self.request, memory)
        control = json.loads(messages[-1]["content"])
        control.update(
            self.contract,
            task="Choose the next batch or submit the exact required outputs for independent verification.",
        )
        if direction:
            control["design_direction"] = direction
        messages[-1] = {"role": "user", "content": encode(control)}
        self.check_size(messages)
        return messages


def planning_input(messages, revision, program, outputs, budget, feedback=None):
    if feedback:
        messages = [
            *messages,
            frame("candidate_feedback", revision, observations=feedback),
        ]
    req, parent, evidence, events = feedback_request(list(messages), revision)
    req[-1] = frame(
        "encode_request",
        revision,
        parent=parent,
        evidence=evidence,
        batch=[e["event"] for e in events],
        task="Encode only the observed changes since the last encoding, including designer edits, actual commitments and failures, in your own compact representation.",
    )
    contract = {
        "symbols_already_bound": sorted(program.symbols),
        "existing_bodies": sorted(program.bodies),
        "required_outputs": list(outputs),
    }
    plan = PlanningInput(revision, req, parent, evidence, events, contract, budget)
    plan.check_size(req)
    return plan


def decode_batch(payload, limit):
    try:
        encode(payload)
    except (ValueError, TypeError, RecursionError):
        raise Rejection("INVALID_BATCH", "expected finite JSON values") from None
    if not isinstance(payload, dict) or payload.keys() - {"actions", "finish"}:
        raise Rejection("INVALID_BATCH", f"1..{limit} instructions or a finish mapping")
    batch = payload.get("actions", [])
    if (
        not isinstance(batch, list)
        or len(batch) > limit
        or not all(
            isinstance(s, dict) and "op" in s and "finish" not in s for s in batch
        )
    ):
        raise Rejection("INVALID_BATCH", "actions must be modelling instructions")
    if "finish" in payload:
        if not isinstance(payload["finish"], dict):
            raise Rejection(
                "INVALID_FINISH", "expected output name to body reference mapping"
            )
        batch = [*batch, {"finish": payload["finish"]}]
    if not batch:
        raise Rejection("INVALID_BATCH", "empty batch")
    return batch
