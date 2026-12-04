"""Compile symbolic proposals against the registered CAD operations."""


from graphlib import TopologicalSorter, CycleError
import re
from cad_sequence import CATALOG, CONSTRUCT, NAME, canonical
from history import DesignError
from scene_arguments import leaves, material_witnesses, normalize_args, remember_vector, solid_prefix
from symbolic import ARITY


class CommandError(DesignError):
    def __init__(self, code, detail, **facts):
        self.diagnostic = {"source": "cad_compiler", "code": code, "detail": detail, **facts}
        self.rewind = None
        super().__init__(detail)


CONSTANTS = {
    "zero": ("length", 0),
    "axis_zero": ("scalar", 0),
    "unit": ("scalar", 1),
    "right_angle": ("angle_deg", 90),
}


def symbols(doc):
    return set(doc["bindings"]) | set(doc["relations"])


def constants(doc):
    reserved = symbols(doc) | set(doc.get("quantities", {}))
    result = {}
    for role, (kind, number) in CONSTANTS.items():
        name = role
        while name in reserved and (
            doc["bindings"].get(name) != number
            or name in doc["relations"]
            or doc.get("quantities", {}).get(name) != kind
        ):
            name += "_constant"
        reserved.add(name)
        result[role] = name
    return result


def extend_dimensions(out, free, relations):
    types = out.setdefault("quantities", {})
    used = symbols(out)
    constant_names = constants(out)
    for role, name in constant_names.items():
        kind, number = CONSTANTS[role]
        if name not in used:
            out["bindings"][name] = number
            types[name] = kind
            used.add(name)
    for name in [*free, *relations]:
        if (
            not isinstance(name, str)
            or not NAME.fullmatch(name)
            or name in used
            or name in types
        ):
            raise DesignError(f"Invalid, duplicate or redefined dimension {name!r}.")
        used.add(name)
    for name in free:
        out["bindings"][name] = None
        types[name] = "length"
    ordered = TopologicalSorter()
    for name, expr in relations.items():
        if (
            not isinstance(expr, list)
            or not expr
            or not isinstance(expr[0], str)
            or ARITY.get(expr[0]) != len(expr) - 1
        ):
            raise DesignError(f"Invalid dimension equation for {name}.")
        op, *args = expr
        args = [a.removeprefix("$") if isinstance(a, str) else a for a in args]
        if any(not isinstance(a, str) or a not in used for a in args):
            raise DesignError(f"Unknown relation operand in {name}: {args!r}.")
        out["relations"][name] = {"kind": op, "args": args}
        ordered.add(name, *(a for a in args if a in relations))
    try:
        order = tuple(ordered.static_order())
    except CycleError as exc:
        raise DesignError("Cyclic dimension relations.") from exc
    for name in order:
        rule = out["relations"][name]
        op = rule["kind"]
        kinds = [types.get(a) for a in rule["args"]]
        if None in kinds:
            raise DesignError(f"Declare the quantity type of operands in {name}.")
        if op == "product" and "scalar" in kinds:
            kind = kinds[1 - kinds.index("scalar")]
        elif op == "ratio" and (kinds[1] == "scalar" or kinds[0] == kinds[1]):
            kind = "scalar" if kinds[0] == kinds[1] else kinds[0]
        elif op not in ("product", "ratio") and len(set(kinds)) == 1:
            kind = kinds[0]
        else:
            raise DesignError(f"Incompatible dimensions in {name}.")
        types[name] = kind
    return types, used, constant_names


def compile_proposal(doc, proposal, *, prefix_has_solid=None, incremental=False):
    authored = canonical(doc, keep_edits=True)
    out = canonical(authored)
    prefix_length = len(out["history"])
    if not incremental and out.get("units") != "m":
        raise DesignError("Scene generation requires a metre document.")
    if not isinstance(proposal, dict) or set(proposal) != {
        "steps",
        "free",
        "relations",
        "result",
    }:
        raise DesignError("Expected steps, free, relations and result.")
    free, relations, steps = (proposal[k] for k in ("free", "relations", "steps"))
    if (
        not isinstance(free, list)
        or not isinstance(relations, dict)
        or not isinstance(steps, list)
        or not 1 <= len(steps) <= 160
    ):
        raise DesignError(
            "A continuation must contain between one and 160 CAD operations."
        )
    if incremental and len(steps) != 1:
        raise DesignError("A CAD interaction must contain exactly one operation.")
    types, used, constant_names = extend_dimensions(out, free, relations)
    known = {e["id"] for e in out["history"]}
    prior = out.get("result") or (out["history"][-1]["id"] if out["history"] else None)
    allowed = set().union(*CATALOG.values())
    links = {}
    vectors = {}
    zero_by_kind = {
        "length": constant_names["zero"],
        "scalar": constant_names["axis_zero"],
    }
    for event in out["history"]:
        remember_vector(event, types, vectors, zero_by_kind)
    for row in steps:
        if not isinstance(row, list) or len(row) not in (4, 5):
            raise DesignError("Invalid operation record.")
        name, on, op, args, *kw = row
        kwargs = kw[0] if kw else {}
        if not isinstance(name, str) or not NAME.fullmatch(name) or name in known:
            raise DesignError(f"Invalid or reused feature ID {name!r}.")
        if isinstance(on, str) and on not in known:
            raise CommandError("CAD_UNBOUND_RECEIVER", "A failed feature does not exist. Repair its construction before using it.",
                               receiver=on, available_receivers=sorted(known))
        if op == "pushPoints" and isinstance(args, list) and len(args) > 1:
            raise CommandError("CAD_POINT_LIST_ARITY", "pushPoints takes one list of points as its only argument.",
                               argument_shape="[[[x, y], [x, y], ...]]",
                               operands="Use $symbol or -$symbol directly in coordinates. Define equations in relations.")
        if (
            not isinstance(op, str)
            or op not in allowed
            or (on is None and op not in CONSTRUCT)
            or (
                on is not None
                and (not isinstance(on, str) or on not in known or op in CONSTRUCT)
            )
        ):
            raise DesignError(f"Unknown operation or receiver at {name}.")
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            raise DesignError("Invalid arguments.")
        args, kwargs = normalize_args(op, args, kwargs, used, vectors)
        references = set()
        for val in leaves([args, kwargs]):
            if type(val) in (float, int):
                raise DesignError(
                    "Literal numbers cannot appear in generated CAD arguments."
                )
            if isinstance(val, str):
                if re.fullmatch(
                    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", val.strip()
                ):
                    raise DesignError(
                        "Use a symbolic reference for numeric CAD arguments."
                    )
                if val.startswith(("$", "-$")) and val.split("$", 1)[1] not in used:
                    raise DesignError(f"Unknown symbol {val}.")
                if val.startswith("@"):
                    if val[1:] not in known:
                        raise DesignError(f"Unknown or forward reference {val}.")
                    references.add(val[1:])
        event = {"id": name, "op": op, "args": args}
        if kwargs:
            event["kwargs"] = kwargs
        if on:
            event["on"] = on
        out["history"].append(event)
        links[name] = references | ({on} if on else set())
        remember_vector(event, types, vectors, zero_by_kind, generated=True)
        known.add(name)
    result = proposal["result"]
    if not isinstance(result, str) or result not in links:
        raise DesignError("Choose a generated feature as the result.")
    reachable = set()
    stack = [result]
    while stack:
        item = stack.pop()
        if item not in reachable:
            reachable.add(item)
            stack.extend(links.get(item, ()))
    if not incremental and (not set(links).issubset(reachable) or (prior and prior not in reachable)):
        raise DesignError(
            "The result must include the active prefix and all generated operations."
        )
    if prior and not incremental:
        if prefix_has_solid is None:
            prefix_has_solid = solid_prefix(out["history"][:prefix_length], prior)
        if prefix_has_solid and not material_witnesses(
            out["history"], prefix_length, prior, result
        ):
            raise DesignError("The result must retain material from the active prefix.")
    out["result"] = result
    out["history"] = authored["history"] + out["history"][prefix_length:]
    return out
