from inspect import signature
from math import isfinite
from local_topology import MM_PER_M
from symbolic import value


POWERS = {"length": 1, "area": 2, "volume": 3, "angle_deg": 0, "count": 0, "scalar": 0}
PARAMETERS = {
    "box": {"length": "length", "width": "length", "height": "length"},
    "rect": {"xLen": "length", "yLen": "length", "w": "length", "h": "length"},
    "circle": {"radius": "length", "r": "length"},
    "extrude": {"until": "length", "taper": "angle_deg"},
    "fillet": {"radius": "length", "d": "length"},
    "chamfer": {"length": "length", "length2": "length"},
    "hole": {"diameter": "length", "depth": "length"},
    "shell": {"thickness": "length"},
    "localTolerance": {"distance": "length"},
    "item": {"i": "count"},
    "polarArray": {
        "radius": "length",
        "startAngle": "angle_deg",
        "angle": "angle_deg",
        "count": "count",
    },
    "workplane": {"offset": "length", "origin": "length"},
    "Workplane": {"origin": "length"},
    "rotate": {
        "axisStartPoint": "length",
        "axisEndPoint": "length",
        "angleDegrees": "angle_deg",
    },
    "Solid.makeCylinder": {
        "radius": "length",
        "height": "length",
        "pnt": "length",
        "dir": "scalar",
        "angleDegrees": "angle_deg",
    },
    "cylinder": {
        "height": "length",
        "radius": "length",
        "direct": "scalar",
        "angle": "angle_deg",
    },
    "Vertex.makeVertex": {"x": "length", "y": "length", "z": "length"},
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


def bound(doc, expr, param, op):
    number = value(doc, expr)
    if doc.get("units", "mm") == "m":
        types = doc.get("quantities", {})
        quantity = types.get(expr.split("$", 1)[1])
        expected = PARAMETERS.get(op, {}).get(param)
        if expected and quantity and quantity != expected:
            raise ValueError(f"{op}.{param} expects {expected}, got {quantity}.")
        unit = expected or quantity
        if unit is None:
            raise ValueError(f"Declare the quantity type of {expr} for {op}.{param}.")
        power = POWERS[unit]
        number *= MM_PER_M**power
    if not isfinite(number):
        raise ValueError("Nonfinite model parameter.")
    return int(number) if float(number).is_integer() else number
