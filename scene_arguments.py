"""Resolve symbolic spellings for numerical parameters in the native API."""

from functools import lru_cache
from itertools import zip_longest

from cad_sequence import CATALOG, CONSTRUCT, walk
from history import DesignError
from units import PARAMETERS, parameter_names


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
        agreed.append(names[0] if all(n in numeric for n in names) else None)
    return agreed, numeric


def normalize_args(op, args, kwargs, symbols):
    positions, numeric = numeric_parameters(op)

    def reference(item):
        if isinstance(item, bool):
            raise DesignError(f"Boolean supplied as a numeric argument to {op}.")
        if isinstance(item, str) and item.removeprefix("-") in symbols:
            return ("-$" if item.startswith("-") else "$") + item.removeprefix("-")
        return item

    return (
        [
            walk(arg, reference)
            if i < len(positions) and positions[i] in numeric
            else arg
            for i, arg in enumerate(args)
        ],
        {
            key: walk(value, reference) if key in numeric else value
            for key, value in kwargs.items()
        },
    )
