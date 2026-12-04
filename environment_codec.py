"""Link native feedback to the verbatim representation written by DeepSeek."""

from hashlib import sha256
import json

from environment_trace import SCHEMA, encode, frame


def digest(value):
    return sha256(encode(value).encode("utf8")).hexdigest()


def pending(messages):
    """The current branch owns its chain. A checkpoint can seed it with a prior link."""
    batch = []
    parent = None
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        data = json.loads(message["content"])
        if data.get("event") in {"encoded_feedback", "encoding_checkpoint"}:
            parent = data["link"]
            break
        batch.append(data)
    return parent, list(reversed(batch))


def feedback_request(messages, revision):
    parent, events = pending(messages)
    if not events:
        return None
    evidence = digest(events)
    control = frame(
        "encode_request",
        revision,
        parent=parent,
        evidence=evidence,
        batch=[event["event"] for event in events],
    )
    return [*messages, control], parent, evidence, events


def authored_frame(revision, parent, evidence, content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty model-authored environment encoding.")
    link = digest([parent, evidence, content])
    return frame(
        "encoded_feedback",
        revision,
        parent=parent,
        evidence=evidence,
        link=link,
        code=content,
    )


def decision_input(encoding_request, memory):
    """Preserve the actual input and verbatim assistant output at provider cache boundaries."""
    record = json.loads(memory["content"])
    code = record.pop("code")
    return [
        *encoding_request,
        {"role": "assistant", "content": code},
        {"role": "user", "content": encode(record)},
    ]


def wire_messages(messages):
    """Lower host provenance frames to the provider wire form; native data and author text survive."""
    result = []
    for message in messages:
        if message["role"] != "user" or not message["content"].startswith("{"):
            result.append(message)
            continue
        try:
            record = json.loads(message["content"])
        except ValueError:
            result.append(message)
            continue
        if not isinstance(record, dict) or record.get("schema") != SCHEMA:
            result.append(message)
            continue
        event = record.get("event")
        if event in {"encode_request", "encoded_feedback", "encoding_checkpoint"}:
            record = {k: v for k, v in record.items() if k not in {"parent", "evidence", "link", "batch"}}
            result.append({"role": "user", "content": encode(record)})
        else:
            result.append(message)
    return result
