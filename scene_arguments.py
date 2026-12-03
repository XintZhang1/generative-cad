"""Resolve symbolic spellings for numerical parameters in the native API."""

from functools import lru_cache
from inspect import signature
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


def object_refs(value):
    return {
        item[1:]
        for item in leaves(value)
        if isinstance(item, str) and item.startswith("@")
    }


@lru_cache(maxsize=None)
def workplane_combine(op):
    if op not in CATALOG["Workplane"]:
        return None
    import cadquery as cq

    parameters = signature(getattr(cq.Workplane, op)).parameters
    if "combine" in parameters:
        return list(parameters).index("combine") - 1, parameters["combine"].default
    return None


def material_inputs(event):
    """IDs supplying solids; guides, cut tools, locations and planes only guide a call."""
    op = event["op"]
    args, kwargs = event.get("args", []), event.get("kwargs", {})

    def argument(index, key, default=None):
        return kwargs.get(key, args[index] if index < len(args) else default)

    if op == "Workplane":
        return object_refs([argument(0, "inPlane"), argument(2, "obj")])
    stack_arg = {
        "newObject": "objlist",
        "copyWorkplane": "obj",
        "Compound.makeCompound": "listOfShapes",
    }
    if op in stack_arg:
        return object_refs(argument(0, stack_arg[op]))
    if op in CONSTRUCT:
        return set()
    combine = workplane_combine(op)
    if combine:
        position, default = combine
        mode = argument(position, "combine", default)
        if mode is False:
            return set()
        if mode is not True and mode not in ("a", "s", "cut"):
            raise DesignError(
                "Use a native boolean or combine mode for the combine argument."
            )
    sources = {event["on"]}
    if op in {"add", "union"}:
        sources.update(object_refs(argument(0, "obj" if op == "add" else "toUnion")))
    elif op in {"fuse", "intersect"}:
        sources.update(
            object_refs([args, kwargs.get("toFuse"), kwargs.get("toIntersect")])
        )
    return sources


def solid_prefix(history, anchor):
    """Conservative solid inference for direct compilation without a prefix replay."""
    ancestors = {anchor}
    for event in reversed(history):
        if event["id"] in ancestors:
            op = event["op"]
            if (
                op.startswith("Solid.")
                or op == "Compound.makeText"
                or workplane_combine(op)
            ):
                return True
            ancestors.update(material_inputs(event))
    return False


def material_witnesses(history, start, anchor, result):
    # Keep the most recent solid location along each surviving material branch.
    paths = {anchor: {anchor}}
    stack_parent = {}
    for event in history[start:]:
        name, op, on = event["id"], event["op"], event.get("on")
        sources = material_inputs(event)
        if (
            op == "end"
            and on in stack_parent
            and not event.get("args")
            and not event.get("kwargs")
        ):
            sources = {stack_parent[on]}
        if op in ("newObject", "copyWorkplane") or workplane_combine(op):
            stack_parent[name] = on
        witnesses = set().union(*(paths.get(source, ()) for source in sources))
        if witnesses and op in {
            "translate",
            "rotate",
            "rotateAboutCenter",
            "mirror",
            "scale",
            "moved",
            "located",
        }:
            witnesses = {name}
        if witnesses:
            paths[name] = witnesses
    return paths.get(result, set())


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
