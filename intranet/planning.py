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
    structured: bool = False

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
        if self.structured:
            brief = self.contract.get("design_brief", "")
            change = self.contract.get("latest_designer_edit")
            current = (
                "The document is empty. Create the requested stock using its named dimensions."
                if not self.contract["existing_bodies"]
                else "Use only the committed bodies and named dimensions in this snapshot."
            )
            control["task"] = (
                f"Designer request: {brief}\n{('Latest change: ' + change) if change else ''}\n{current} Choose the advertised CAD operation that produces the specified shape. If an existing body already satisfies the delivery, return only finish with the exact output mapping."
            )
            control["response"] = (
                "Put the next operation in actions (one item), optional future operations in ahead, and optional exact output mapping in finish. Choose a suitable lookahead length. Use the actual design brief and committed bodies here. A body mentioned only in the encoding is unavailable."
            )
        if direction:
            control["design_direction"] = direction
        messages[-1] = {"role": "user", "content": encode(control)}
        self.check_size(messages)
        return messages


def planning_input(
    messages, revision, program, outputs, budget, feedback=None, *, structured=False
):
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
    if structured:
        occupied = (*program.symbols, *program.bodies)
        prefix = f"r{revision}_"
        suffix = 0
        while any(key.startswith(prefix) for key in occupied):
            suffix += 1
            prefix = f"r{revision}_{suffix}_"
        contract["fresh_id_prefix"] = prefix
        for message in reversed(messages):
            if message["role"] == "user":
                info = json.loads(message["content"])
                if "operations" in info:
                    contract["legal_operations"] = info["operations"]
                    contract["can_solve"] = (
                        info.get("kernels", {}).get("constraints", {}).get("status")
                        == "registered"
                    )
                    break
        document = json.loads(messages[1]["content"]).get("document", {})
        contract["design_brief"] = document.get("brief", "")
        edits = [
            json.loads(m["content"])
            for m in messages
            if m["role"] == "user" and '"designer_edit"' in m["content"]
        ]
        contract["latest_designer_edit"] = next(
            (
                e.get("instruction")
                for e in reversed(edits)
                if e.get("event") == "designer_edit"
            ),
            None,
        )
        event = json.loads(req[-1]["content"])
        event["task"] = (
            "Return one compact code for observed facts only, in a notation of your choice. No planned operations, no actions array. The host has committed these bodies: "
            + str(sorted(program.bodies))
            + ". Record the requested shape and driving symbols as observations."
        )
        req[-1] = {"role": "user", "content": encode(event)}
    plan = PlanningInput(
        revision, req, parent, evidence, events, contract, budget, structured
    )
    plan.check_size(req)
    return plan


def decode_batch(payload, limit):
    try:
        encode(payload)
    except (ValueError, TypeError, RecursionError):
        raise Rejection("INVALID_BATCH", "expected finite JSON values") from None
    if not isinstance(payload, dict) or payload.keys() - {"actions", "ahead", "finish"}:
        raise Rejection("INVALID_BATCH", f"1..{limit} instructions or a finish mapping")
    batch = payload.get("actions", [])
    if "ahead" in payload:
        if (
            not isinstance(batch, list)
            or len(batch) != 1
            or not isinstance(payload["ahead"], list)
        ):
            raise Rejection("INVALID_BATCH", "ahead follows one visible action")
        batch = [*batch, *payload["ahead"]]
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
