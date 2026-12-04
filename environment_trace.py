"""Append-only, model-visible records of environment checks and designer changes."""

import json


SCHEMA = "cad-environment/1"
# Keep the request prefix intact between checkpoints; bound retained conversation text.
CHECKPOINT_BYTES = 128 * 1024
CONTRACT_KEYS = {
    "dialect",
    "operations_by_receiver",
    "operation_parameters",
    "operations",
    "relation_operators",
    "mate_vocabulary",
}


def encode(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def frame(event, revision, **facts):
    return {
        "role": "user",
        "content": encode(
            {"schema": SCHEMA, "event": event, "revision": revision, **facts}
        ),
    }


def initial(instruction, observation):
    contracts = {k: v for k, v in observation.items() if k in CONTRACT_KEYS}
    facts = {k: v for k, v in observation.items() if k not in CONTRACT_KEYS}
    return [
        {
            "role": "system",
            "content": instruction + "\nRegistered interfaces\n" + encode(contracts),
        },
        frame("snapshot", observation["revision"], state=facts),
    ]


def delta(before, after):
    patch = {"set": {}, "append": {}, "map_patch": {}, "remove": sorted(before.keys() - after.keys())}
    for key, new in after.items():
        old = before.get(key)
        if key in before and old == new:
            continue
        if isinstance(old, list) and isinstance(new, list) and new[: len(old)] == old:
            patch["append"][key] = new[len(old) :]
        elif key in {"symbols", "kernel", "kernel_symbol_aliases"} and isinstance(old, dict) and isinstance(new, dict):
            changes = {k: v for k, v in new.items() if k not in old or v != old[k]}
            removed = sorted(old.keys() - new.keys())
            change = {k: v for k, v in {"update": changes, "remove": removed}.items() if v}
            if len(encode(change)) < len(encode(new)):
                patch["map_patch"][key] = change
            else:
                patch["set"][key] = new
        else:
            patch["set"][key] = new
    return {k: v for k, v in patch.items() if v}


def references(action):
    if not isinstance(action, dict):
        return {}
    if action.get("kind") == "cad":
        row = action.get("step")
        if isinstance(row, list) and len(row) >= 3:
            return {"feature": row[0], "receiver": row[1], "operation": row[2]}
    return {k: action[k] for k in ("symbol", "tokens", "target") if k in action}


def check_frame(revision, action, observation, *, inspected=False):
    return frame(
        "inspection" if inspected else "check_failed",
        revision,
        attempted=references(action),
        check=observation,
        committed=False,
        repair_scope="current decision" if not inspected else None,
        rewind=observation.get("revise_committed_index"),
    )


def checkpoint(messages, instruction, observation, budget=CHECKPOINT_BYTES):
    if sum(len(m["content"].encode("utf8")) for m in messages) <= budget:
        return messages
    # Preserve the last actual diagnostic alongside a complete current snapshot.
    recent = next(
        (
            m
            for m in reversed(messages)
            if m["role"] == "user"
            and json.loads(m["content"]).get("event")
            in {"check_failed", "rejected", "asked"}
        ),
        None,
    )
    base = initial(instruction, observation)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message["role"] != "user":
            continue
        record = json.loads(message["content"])
        if record.get("event") in {"encoded_feedback", "encoding_checkpoint"}:
            code = record.get("code")
            if code is None:
                previous = messages[index - 1]
                if index == 0 or previous["role"] != "assistant":
                    raise ValueError("Environment encoding lost its author message.")
                code = previous["content"]
            base.insert(1, frame("encoding_checkpoint", record["revision"], link=record["link"], code=code))
            break
    if recent:
        base.append(
            frame(
                "last_feedback",
                observation["revision"],
                prior=json.loads(recent["content"]),
            )
        )
    return base
