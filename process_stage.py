"""Declarative exit conditions evaluated on the active CAD result after native replay."""

from cad_sequence import NAME, vocabulary
from history import DesignError
from symbolic import NeedValues, value


def stage_contract(spec):
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) - {
        "id",
        "objective",
        "allowed_ops",
        "exit",
        "required_bindings",
    }:
        raise DesignError("Invalid process_stage contract.")
    for key in ("id", "objective"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise DesignError(f"process_stage requires a non-empty {key}.")
    known = set(vocabulary())
    ops = spec.get("allowed_ops")
    if (
        not isinstance(ops, list)
        or not ops
        or any(not isinstance(op, str) or op not in known for op in ops)
    ):
        raise DesignError("allowed_ops must list supported CAD operations.")
    exit_when = spec.get("exit")
    if (
        not isinstance(exit_when, dict)
        or not exit_when
        or set(exit_when)
        - {
            "active_op",
            "kernel_all",
        }
    ):
        raise DesignError("A stage exit requires active_op or kernel_all.")
    if "active_op" in exit_when and (
        not isinstance(exit_when["active_op"], str)
        or exit_when["active_op"] not in known
    ):
        raise DesignError("Unknown CAD operation in stage exit.")
    if "kernel_all" in exit_when:
        tokens = exit_when["kernel_all"]
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(not isinstance(token, str) or "." not in token for token in tokens)
        ):
            raise DesignError("kernel_all must list native state tokens.")
    bindings = spec.get("required_bindings", [])
    if not isinstance(bindings, list) or any(
        not isinstance(name, str) or not NAME.fullmatch(name) for name in bindings
    ):
        raise DesignError("required_bindings must list symbol names.")
    return spec


def stage_identity(stage):
    exit_when = stage["exit"]
    return (
        stage["id"],
        stage["objective"],
        frozenset(stage["allowed_ops"]),
        frozenset(stage.get("required_bindings", [])),
        exit_when.get("active_op"),
        frozenset(exit_when.get("kernel_all", [])),
    )


def stage_observation(stage, current):
    doc = current.document
    missing = set()
    for symbol in stage.get("required_bindings", []):
        try:
            value(doc, "$" + symbol)
        except NeedValues as exc:
            missing.update(exc.names)
    history = doc["history"]
    active_id = doc.get("result") or (history[-1]["id"] if history else None)
    active_op = next((s["op"] for s in history if s["id"] == active_id), None)
    goal = stage["exit"]
    missing_tokens = sorted(
        set(goal.get("kernel_all", [])) - set(current.kernel_tokens)
    )
    complete = (
        not missing
        and not missing_tokens
        and ("active_op" not in goal or goal["active_op"] == active_op)
    )
    return {
        "stage_id": stage["id"],
        "active_op": active_op,
        "complete": complete,
        "missing_kernel_tokens": missing_tokens,
        "unbound": sorted(missing),
    }
