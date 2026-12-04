"""Compile site command names and revision-bound references into an output grammar."""

import json

IDENTIFIER = "[A-Za-z][A-Za-z0-9_]{0,63}"
NAME = {"type": "string", "pattern": "^" + IDENTIFIER + "$"}
LENGTH = {"type": "string", "pattern": "^[$]" + IDENTIFIER + "$"}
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
    prefix = control["fresh_id_prefix"]
    fresh = {
        "type": "string",
        "pattern": "^" + prefix + "[A-Za-z0-9_]{1," + str(64 - len(prefix)) + "}$",
    }

    def instruction(first):
        lengths = {"enum": known} if first else LENGTH
        solids = {"enum": bodies} if first else BODY
        groups = {}
        for name, params in ops.items():
            if name in ("solve", "derive"):
                continue
            slots = tuple("body" if p.startswith("@") else "length" for p in params)
            if first and (
                ("body" in slots and not bodies) or ("length" in slots and not known)
            ):
                continue
            # Primitives share the same operand type. Keep their names together for the model.
            group = slots if len(set(slots)) > 1 else slots[:1]
            groups.setdefault(group, []).append((name, len(slots)))
        choices = []
        for slots, signatures in groups.items():
            arities = [n for _, n in signatures]
            args = {"type": "array", "minItems": min(arities), "maxItems": max(arities)}
            types = [solids if s == "body" else lengths for s in slots]
            if len(types) == 1:
                args["items"] = types[0]
            elif types:
                args["prefixItems"] = types
            choices.append(
                record(
                    {
                        "id": fresh,
                        "op": {"enum": [n for n, _ in signatures]},
                        "args": args,
                    }
                )
            )
        if "derive" in ops and (known or not first):
            forms = []
            for operators, count in (
                (["half", "twice", "neg"], 1),
                (["add", "sub"], 2),
            ):
                forms.append(
                    {
                        "type": "array",
                        "prefixItems": [{"enum": operators}] + [lengths] * count,
                        "minItems": count + 1,
                        "maxItems": count + 1,
                    }
                )
            choices.append(
                record(
                    {"id": fresh, "op": {"const": "derive"}, "args": {"anyOf": forms}}
                )
            )
        if control.get("can_solve"):
            choices.append(
                record(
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
            )
        return {"anyOf": choices}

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
        proposal = {"anyOf": [submit, proposal]}
    return {
        "type": "json_schema",
        "json_schema": {"name": "cad_decision", "schema": proposal},
    }
