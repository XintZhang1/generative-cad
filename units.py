from inspect import signature
from math import isfinite
from local_topology import MM_PER_M
from symbolic import value


POWERS = {"length": 1, "area": 2, "volume": 3, "angle_deg": 0, "count": 0, "scalar": 0}
SCALAR = {
    "pntcount",
    "nsides",
    "n",
    "n1",
    "n2",
    "xcount",
    "ycount",
    "count",
    "degree",
    "mindeg",
    "maxdeg",
    "factor",
    "scale",
    "normal",
    "dir",
    "xdir",
    "ydir",
    "zdir",
    "direction",
    "rotate",
    "rotation",
    "tangent",
    "tangents",
    "weights",
    "parameters",
    "startparam",
    "stopparam",
    "start",
    "stop",
    "num",
    "nth",
    "i",
}


def parameter_names(action, op):
    known = {
        "Vertex.makeVertex": ["x", "y", "z"],
        "localTolerance": ["distance"],
        "Vector": ["x", "y", "z"],
    }
    if op in known:
        return known[op]
    try:
        return list(signature(action).parameters)
    except (TypeError, ValueError):
        return []


def bound(doc, expr, param):
    number = value(doc, expr)
    if doc.get("units", "mm") == "m":
        types = doc.get("quantities", {})
        quantity = types.get(expr.split("$", 1)[1])
        if quantity:
            power = POWERS[quantity]
        else:
            field = param.lower()
            if not field or field in ("args", "kwargs"):
                raise ValueError(f"Declare the quantity type of {expr}.")
            power = 0 if "angle" in field or "count" in field or field in SCALAR else 1
        number *= MM_PER_M**power
    if not isfinite(number):
        raise ValueError("Nonfinite model parameter.")
    return int(number) if float(number).is_integer() else number
