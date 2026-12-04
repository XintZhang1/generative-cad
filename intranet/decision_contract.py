"""Compile site command names and revision-bound references into an output grammar."""

import json

IDENTIFIER = "[A-Za-z][A-Za-z0-9_]{0,63}"
NAME = {"type": "string", "pattern": "^" + IDENTIFIER + "$"}
REFERENCE = {"type": "string", "pattern": "^[$@]" + IDENTIFIER + "$"}
BODY = {"type": "string", "pattern": "^@" + IDENTIFIER + "$"}


def record(fields, required=None):
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields) if required is None else required,
        "additionalProperties": False,
    }


def response_format(messages):
    control = json.loads(messages[-1]["content"])
    ops = control["legal_operations"]
    known = ["$" + k for k in control["symbols_already_bound"]]
    bodies = ["@" + k for k in control["existing_bodies"]]
    math_ops = ["add", "sub", "neg", "half", "twice"]
    prefix = control["fresh_id_prefix"]
    fresh = {
        "type": "string",
        "pattern": "^" + prefix + "[A-Za-z0-9_]{1," + str(64 - len(prefix)) + "}$",
    }

    def instruction(first):
        names = [
            k
            for k, params in ops.items()
            if k != "solve"
            and (not first or bodies or not any(p.startswith("@") for p in params))
        ]
        args = (
            {"enum": [*known, *bodies, *math_ops]}
            if first
            else {"anyOf": [REFERENCE, {"enum": math_ops}]}
        )
        action = record(
            {
                "id": fresh,
                "op": {"type": "string", "enum": names},
                "args": {"type": "array", "items": args},
            }
        )
        if not control.get("can_solve"):
            return action
        solve = record(
            {
                "op": {"const": "solve"},
                "unknowns": {"type": "array", "items": NAME, "minItems": 1},
                "constraints": {
                    "type": "array",
                    "items": {"type": "object"},
                    "minItems": 1,
                },
            }
        )
        return {"anyOf": [action, solve]}

    actions = {
        "type": "array",
        "items": instruction(True),
        "minItems": 1,
        "maxItems": 1,
    }
    ahead = {"type": "array", "items": instruction(False), "minItems": 1}
    finish = record({k: BODY for k in control["required_outputs"]})
    proposal = record(
        {"actions": actions, "ahead": ahead, "finish": finish}, ["actions"]
    )
    if bodies:
        submit = record(
            {
                "finish": record(
                    {k: {"enum": bodies} for k in control["required_outputs"]}
                )
            }
        )
        proposal = {"anyOf": [proposal, submit]}
    return {
        "type": "json_schema",
        "json_schema": {"name": "cad_decision", "schema": proposal},
    }
