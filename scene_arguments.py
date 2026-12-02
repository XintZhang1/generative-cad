"""Resolve symbolic spellings for numerical parameters in the native API."""

from functools import lru_cache
from itertools import zip_longest

from cad_sequence import CATALOG, CONSTRUCT, walk
from history import DesignError
from units import PARAMETERS, parameter_names


def leaves(tree):
    if isinstance(tree, (list, dict)):
        for child in tree.values() if isinstance(tree, dict) else tree:
            yield from leaves(child)
    else:
        yield tree


def remember_vector(event, quantities, vectors, zero_by_kind, *, generated=False):
    if event["op"] != "Vector":
        return
    kinds = set()
    for item in leaves([event.get("args", []), event.get("kwargs", {})]):
        if isinstance(item, str) and item.startswith(("$", "-$")):
            symbol = item.split("$", 1)[1]
            if symbol in zero_by_kind.values():
                continue
            kind = quantities.get(symbol)
            if kind:
                kinds.add(kind)
        elif isinstance(item, str) and item.startswith("@"):
            kinds.update(vectors.get(item[1:], ()))
    vectors[event["id"]] = kinds
    if generated and len(kinds) == 1:
        zero = zero_by_kind.get(next(iter(kinds)))
        if zero:

            def typed_zero(item):
                if (
                    isinstance(item, str)
                    and item.startswith(("$", "-$"))
                    and item.split("$", 1)[1] in zero_by_kind.values()
                ):
                    return ("-$" if item.startswith("-") else "$") + zero
                return item

            for key in ("args", "kwargs"):
                if key in event:
                    event[key] = walk(event[key], typed_zero)


@lru_cache(maxsize=None)
def numeric_parameters(op):
    import cadquery as cq

    if op == "Vector":
        return ("x", "y", "z"), {"x", "y", "z"}
    types = PARAMETERS.get(op, {})
    # These parameters additionally accept native string literals.
    numeric = set(types) - {"until", "mirrorPlane"}
    if not numeric:
        return (), set()
    if op == "localTolerance":
        return ("distance",), numeric
    if op in CONSTRUCT:
        owner, _, method = op.partition(".")
        action = getattr(cq, owner)
        if method:
            action = getattr(action, method)
        return parameter_names(action, op), numeric
    signatures = []
    for cls in (cq.Shape, cq.Workplane, cq.Sketch):
        if op in CATALOG[cls.__name__]:
            names = parameter_names(getattr(cls, op), op)
            signatures.append([n for n in names if n != "self"])
    agreed = []
    for names in zip_longest(*signatures):
        if all(n in numeric for n in names) or len(set(names)) == 1:
            agreed.append(names[0])
        else:
            agreed.append(None)
    return agreed, numeric


def normalize_args(op, args, kwargs, symbols, vectors=None):
    positions, numeric = numeric_parameters(op)
    dimensions = PARAMETERS.get(op, {})

    def argument(value, param):
        expected = dimensions.get(param)
        if vectors and expected:
            for item in leaves(value):
                if isinstance(item, str) and item.startswith("@"):
                    for kind in sorted(vectors.get(item[1:], ())):
                        if kind != expected:
                            raise DesignError(
                                f"{op}.{param} expects {expected}, got {kind} in {item}."
                            )
        if param not in numeric:
            return value

        def reference(item):
            if isinstance(item, bool):
                raise DesignError(f"Boolean supplied as a numeric argument to {op}.")
            if isinstance(item, str) and item.removeprefix("-") in symbols:
                return ("-$" if item.startswith("-") else "$") + item.removeprefix("-")
            return item

        return walk(value, reference)

    return (
        [
            argument(arg, positions[i]) if i < len(positions) else arg
            for i, arg in enumerate(args)
        ],
        {key: argument(value, key) for key, value in kwargs.items()},
    )
