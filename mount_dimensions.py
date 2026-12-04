"""Resolve symbolic mount dimensions at the native boundary."""


from history import DesignError
from local_topology import MM_PER_M
from symbolic import value


def length_mm(doc, ref):
    if not isinstance(ref, str) or not ref.startswith(("$", "-$")):
        raise DesignError("Mount lengths must reference symbols")
    name = ref.split("$", 1)[1]
    if doc.get("quantities", {}).get(name, "length") != "length":
        raise DesignError("A mount length needs a length symbol")
    return value(doc, ref) * (MM_PER_M if doc.get("units") == "m" else 1)


def required_travel(doc, mount):
    distance = (
        length_mm(doc, mount["required_travel"]) if "required_travel" in mount else 0
    )
    if distance < 0:
        raise DesignError("Required travel must be nonnegative")
    return distance
