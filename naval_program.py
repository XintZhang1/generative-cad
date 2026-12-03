"""Evaluate drawing symbols for the hull work package."""


import math
import re
from history import DesignError
from symbolic import ARITY, value


NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")


KINDS = {"length", "area", "volume", "angle_deg", "count", "scalar"}


def _name(obj):
    return isinstance(obj, str) and NAME.fullmatch(obj) is not None


def _dimensions(relations, bindings, quantities):
    if not isinstance(bindings, dict) or not isinstance(relations, dict):
        raise DesignError("Bindings and relations must be maps.")
    types = dict(quantities or {})
    values = {}
    for name, number in bindings.items():
        if (
            not _name(name)
            or type(number) not in (int, float)
            or not math.isfinite(number)
        ):
            raise DesignError(f"Supply a finite local binding for {name!r}.")
        kind = types.setdefault(name, "length")
        if kind not in KINDS or (kind == "count" and not float(number).is_integer()):
            raise DesignError(f"Invalid local quantity type or count for {name}.")
        values[name] = number
    if set(types) - set(bindings):
        raise DesignError("Quantity types must correspond to local input bindings.")
    pending = {}
    for name, expr in relations.items():
        if not _name(name) or name in values or not isinstance(expr, list) or not expr:
            raise DesignError(f"Invalid or redefined relation {name!r}.")
        op, *operands = expr
        if not isinstance(op, str) or ARITY.get(op) != len(operands):
            raise DesignError(f"Invalid relation operator or arity at {name}.")
        operands = [a.removeprefix("$") if isinstance(a, str) else a for a in operands]
        if any(
            not _name(a) or (a not in bindings and a not in relations) for a in operands
        ):
            raise DesignError(f"Unknown or non-symbolic operand at {name}.")
        pending[name] = {"kind": op, "args": operands}
    while pending:
        before = len(pending)
        for name, expr in list(pending.items()):
            args = expr["args"]
            if any(a not in values for a in args):
                continue
            op, kinds = expr["kind"], [types[a] for a in args]
            if op == "product" and "scalar" in kinds:
                kind = kinds[1 - kinds.index("scalar")]
            elif op == "ratio" and (kinds[0] == kinds[1] or kinds[1] == "scalar"):
                kind = "scalar" if kinds[0] == kinds[1] else kinds[0]
            elif op not in ("product", "ratio") and len(set(kinds)) == 1:
                kind = kinds[0]
            else:
                raise DesignError(f"Incompatible quantity types at {name}.")
            number = value({"bindings": values, "relations": {name: expr}}, "$" + name)
            if not math.isfinite(number) or (
                kind == "count" and not float(number).is_integer()
            ):
                raise DesignError(f"Invalid derived quantity at {name}.")
            values[name], types[name] = number, kind
            del pending[name]
        if len(pending) == before:
            raise DesignError("Cyclic engineering dimension relations.")
    return values, types


def resolve_dimensions(program, bindings, *, quantities=None):
    """Resolve the model's symbols once against local metre-based drawing data."""
    return _dimensions(program["relations"], bindings, quantities)[0]


def symbol_value(reference, values):
    if not isinstance(reference, str) or not reference.startswith(("$", "-$")):
        raise DesignError("Expected a signed $dimension reference.")
    name = reference.split("$", 1)[1]
    if name not in values:
        raise DesignError(f"Unknown dimension {name}.")
    return -values[name] if reference.startswith("-$") else values[name]
