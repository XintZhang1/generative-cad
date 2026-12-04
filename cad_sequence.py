"""Declarative CadQuery histories. Each call has a stable ID and an explicit receiver."""

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from math import isfinite
import json
import os
from pathlib import Path
import re

from history import DesignError
from native_faults import BackendFault, component
from symbolic import NeedValues
from local_topology import apply_object, local_tolerance, topology_shape
from units import POWERS, bound, parameter_names


DIALECT = "cadquery-2.8"
WORKPLANE = frozenset(
    """
add ancestors bezier box cboreHole center chamfer circle clean close combine compounds
consolidateWires copyWorkplane cskHole cut cutBlind cutThruAll cylinder edges ellipse ellipseArc
end extrude faces fillet findSolid first hLine hLineTo hole interpPlate intersect item last
line lineTo loft mirror mirrorX mirrorY move moveTo newObject offset2D placeSketch polarArray
polarLine polarLineTo polygon polyline pushPoints radiusArc rarray rect revolve rotate
rotateAboutCenter sagittaArc section shell shells siblings sketch slot2D solids sphere
spline splineApprox split sweep tag tangentArcPoint text threePointArc toPending transformed
translate twistExtrude union vLine vLineTo val vals vertices wedge wire wires workplane workplaneFromTagged
""".split()
)
SKETCH = frozenset(
    """
add arc assemble bezier chamfer circle clean close constrain copy delete distribute edge edges
ellipse face faces fillet finalize hull located moved offset parray polygon push rarray rect
regularPolygon replace reset segment select slot solve spline subtract tag trapezoid val vals vertices wires
""".split()
)
FACTORIES = {
    "Vertex": "makeVertex",
    "Edge": "makeBezier makeCircle makeEllipse makeLine makeSpline makeSplineApprox makeTangentArc makeThreePointArc",
    "Wire": "assembleEdges makeCircle makeEllipse makeHelix makePolygon",
    "Face": "makeFromWires makeNSidedSurface makePlane makeRuledSurface makeSplineApprox",
    "Shell": "makeShell",
    "Solid": "extrudeLinear makeBox makeCone makeCylinder makeLoft makeSolid makeSphere makeTorus makeWedge revolve sweep sweep_multi",
    "Compound": "makeCompound makeText",
}
CONSTRUCT = frozenset(
    ("Workplane", "Sketch", "Vector", "Location", "Plane")
) | frozenset(
    cls + "." + name for cls, names in FACTORIES.items() for name in names.split()
)
SHAPE = frozenset(
    "cut fuse intersect split clean fix mirror scale rotate translate moved located".split()
)
CATALOG = {
    "Workplane": WORKPLANE,
    "Sketch": SKETCH,
    "Shape": SHAPE,
    "construct": CONSTRUCT,
    "topology": frozenset({"localTolerance"}),
}
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
PLANES = (
    "XY",
    "YZ",
    "XZ",
    "YX",
    "ZY",
    "ZX",
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
)


class ReplayError(DesignError):
    def __init__(self, status, index, op, detail):
        self.status, self.index, self.op = status, index, op
        super().__init__(f"{status} at step {index + 1} ({op}): {detail}")


def walk(tree, leaf):
    if isinstance(tree, (tuple, list)):
        return [walk(x, leaf) for x in tree]
    if isinstance(tree, dict):
        return {k: walk(v, leaf) for k, v in tree.items()}
    return leaf(tree)


def is_sequence(doc):
    return isinstance(doc, dict) and "dialect" in doc


def canonical(doc, *, keep_edits=False):
    if not is_sequence(doc) or not isinstance(doc.get("history"), list):
        raise DesignError("Expected a dialect and an ordered history.")
    if doc["dialect"] != DIALECT:
        raise ReplayError("unsupported_dialect", 0, "dialect", str(doc["dialect"]))
    if doc.get("units", "mm") not in ("m", "mm"):
        raise DesignError("Choose metres or millimetres for linear parameters.")
    if not isinstance(doc.get("quantities", {}), dict) or any(
        v not in POWERS for v in doc.get("quantities", {}).values()
    ):
        raise DesignError("Invalid symbol quantity type.")
    result = deepcopy(doc)
    for k in ("bindings", "relations"):
        if not isinstance(result.setdefault(k, {}), dict):
            raise DesignError(f"{k} must be an object.")
    from symbolic import as_document

    as_document({k: result[k] for k in ("bindings", "relations")} | {"history": []})
    ops, seen = [], {}
    authored = [] if keep_edits else None
    for i, event in enumerate(result["history"]):
        if not isinstance(event, dict) or not isinstance(event.get("op"), str):
            raise ReplayError("invalid_input", i, "?", "Missing operation name.")
        op = event["op"]
        if op == "edit":
            target = event.get("target")
            if (
                not isinstance(target, str)
                or target not in seen
                or set(event) - {"op", "target", "args", "kwargs"}
            ):
                raise ReplayError(
                    "invalid_input", i, op, "Invalid edit target or fields."
                )
            step = seen[target]
        else:
            name = event.get("id")
            if not isinstance(name, str) or not NAME.fullmatch(name) or name in seen:
                raise ReplayError(
                    "invalid_input", i, op, "Expected a unique identifier."
                )
            if set(event) - {"op", "id", "on", "args", "kwargs"}:
                raise ReplayError(
                    "invalid_input", i, op, "Unexpected fields for this dialect."
                )
            step = {"id": name, "op": op}
            if "on" in event:
                step["on"] = event["on"]
            seen[name] = step
            ops.append(step)

        def symbolize(item):
            if type(item) in (int, float):
                if not isfinite(item):
                    raise ReplayError("invalid_input", i, op, "Non-finite literal.")
                name = f"literal_{i}_{len(result['bindings'])}"
                while name in result["bindings"] or name in result["relations"]:
                    name += "_"
                result["bindings"][name] = item
                return "$" + name
            return item

        for field, kind in (("args", list), ("kwargs", dict)):
            if field in event:
                if not isinstance(event[field], kind):
                    raise ReplayError("invalid_input", i, op, f"Invalid {field}.")
                step[field] = walk(event[field], symbolize)
        if authored is not None:
            entry = dict(event)
            for field in ("args", "kwargs"):
                if field in event:
                    entry[field] = step[field]
            authored.append(entry)
    result["history"] = authored if keep_edits else ops
    return result


def vocabulary():
    return sorted(CONSTRUCT | WORKPLANE | SKETCH | SHAPE)


@dataclass
class Execution:
    document: dict
    objects: dict
    result: object
    shape: object
    volume: float
    construction_shape: object
    native_history: dict

    @cached_property
    def kernel_tokens(self):
        from kernel_tokens import kernel_state

        return kernel_state(self)


def geometry(obj):
    import cadquery as cq

    if isinstance(obj, cq.Workplane):
        shapes = [s for s in obj.vals() if isinstance(s, cq.Shape)]
        if not any(shape.Solids() for shape in shapes):
            try:
                body = obj.findSolid()
            except ValueError:
                pass
            else:
                if isinstance(body, cq.Shape):
                    shapes = [body]
    elif isinstance(obj, cq.Sketch):
        shapes = [s for s in obj if isinstance(s, cq.Shape)]
    elif isinstance(obj, cq.Shape):
        shapes = [obj]
    elif isinstance(obj, (list, tuple)):
        shapes = [s for s in obj if isinstance(s, cq.Shape)]
    else:
        shapes = []
    if not shapes:
        return None, 0.0
    shape = shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if not shape.isValid():
        raise ValueError("Invalid OCCT B-rep.")
    return shape.wrapped, sum(s.Volume() for s in shape.Solids())


def copy_branch(root):
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    pending, visited, shapes = [root], set(), []
    while pending:
        value = pending.pop()
        if id(value) in visited:
            continue
        visited.add(id(value))
        if isinstance(value, cq.Shape):
            shapes.append(value)
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            pending.extend(value)
        elif type(value).__module__.startswith("cadquery.") and hasattr(
            value, "__dict__"
        ):
            pending.extend(vars(value).values())

    if not shapes:
        return deepcopy(root)
    assembly = cq.Compound.makeCompound(shapes)
    mapping = BRepBuilderAPI_Copy(assembly.wrapped, False, False)
    memo = {}
    for original in shapes:
        native = original.wrapped
        detached = type(original)(
            mapping.ModifiedShape(native).Oriented(native.Orientation())
        )
        detached.forConstruction = original.forConstruction
        detached.label = original.label
        memo[id(original)] = detached
    return deepcopy(root, memo)


def _execute(document, positions=None, trigger=None):
    import cadquery as cq
    from collections import Counter

    sources = {"source_transition", "step_stock"}.intersection(document)
    if sources:
        prefix = next(iter(document["history"]), {})
        if (len(sources) != 1 or prefix.get("op") != "Workplane" or prefix.get("on") is not None
                or prefix.get("args") or prefix.get("kwargs") or not isinstance(document[next(iter(sources))], str)):
            raise DesignError("A native source requires one source identifier and an initial Workplane without arguments.")
    objects = {}
    histories = {}
    prepared = set()
    output = None
    uses = Counter()
    for event in document["history"]:
        if "on" in event:
            uses[event["on"]] += 1

        def count_ref(x):
            if isinstance(x, str) and x.startswith("@"):
                uses[x[1:]] += 1

        walk([event.get("args", []), event.get("kwargs", {})], count_ref)
    if document.get("result"):
        uses[document["result"]] += 1

    def consume(name):
        obj = objects[name]
        uses[name] -= 1
        if uses[name] > 0 and isinstance(obj, (cq.Sketch, cq.Workplane)):
            return copy_branch(obj)
        return obj

    for i, step in enumerate(document["history"]):
        if positions is not None:
            i = positions[i]
        op = step["op"]
        checkpoint = os.getenv("CAD_REPLAY_JOURNAL")
        if checkpoint:
            (Path(checkpoint) / "step.json").write_text(
                json.dumps([trigger, "edit"] if trigger is not None else [i, op]),
                encoding="utf8",
            )
        if op not in CONSTRUCT | WORKPLANE | SKETCH | SHAPE | {"localTolerance"}:
            raise ReplayError("unsupported_command", i, op, "No native adapter.")

        def resolve(item, param):
            if isinstance(item, str) and item.startswith(("$", "-$")):
                return bound(document, item, param, op)
            if isinstance(item, str) and item.startswith("@"):
                if item[1:] not in objects:
                    raise ValueError("Unknown or forward object reference.")
                return consume(item[1:])
            return item

        try:
            traced = None
            if op == "localTolerance":
                from functools import partial

                action = partial(local_tolerance, consume(step["on"]))
            elif op in CONSTRUCT and "on" not in step:
                if op == "Workplane" and i == 0 and ("step_stock" in document or "source_transition" in document):
                    from functools import partial

                    if "source_transition" in document:
                        from source_history import workplane
                        action = partial(workplane, document["source_transition"])
                    else:
                        from source_stock import workplane
                        action = partial(workplane, document["step_stock"])
                elif "." in op:
                    cls, method = op.split(".")
                    action = getattr(getattr(cq, cls), method)
                else:
                    action = getattr(cq, op)
            else:
                receiver = consume(step["on"])
                allowed = (
                    WORKPLANE
                    if isinstance(receiver, cq.Workplane)
                    else SKETCH
                    if isinstance(receiver, cq.Sketch)
                    else SHAPE
                    if isinstance(receiver, cq.Shape)
                    else ()
                )
                if op not in allowed:
                    raise ReplayError(
                        "invalid_receiver", i, op, "Incompatible receiver type."
                    )
                action = getattr(receiver, op)
                if (
                    isinstance(receiver, cq.Shape)
                    and op in ("cut", "intersect", "fuse")
                    and getattr(type(receiver), op) is getattr(cq.Shape, op)
                ):
                    traced = receiver
            names = parameter_names(action, op) if document.get("units") == "m" else []
            args = [
                walk(v, lambda x: resolve(x, names[j] if j < len(names) else ""))
                for j, v in enumerate(step.get("args", []))
            ]
            kwargs = {
                k: walk(v, lambda x: resolve(x, k))
                for k, v in step.get("kwargs", {}).items()
            }
            if (
                step.get("on")
                and isinstance(objects[step["on"]], cq.Sketch)
                and op in ("segment", "arc")
            ):

                def vector_arg(arg):
                    return (
                        tuple(arg)
                        if isinstance(arg, list)
                        and len(arg) in (2, 3)
                        and all(type(x) in (float, int) for x in arg)
                        else arg
                    )

                args = [vector_arg(arg) for arg in args]
                kwargs = {k: vector_arg(v) for k, v in kwargs.items()}
            if traced is not None:
                from inspect import signature
                from kernel_tokens import native_boolean

                signature(action).bind(*args, **kwargs)
                output, histories[step["id"]] = native_boolean(
                    traced, op, *args, **kwargs
                )
            else:
                if op == "solve":
                    with component("constraints"):
                        output = action(*args, **kwargs)
                else:
                    output = action(*args, **kwargs)
            output = apply_object(output, prepared)
            objects[step["id"]] = output
        except (ReplayError, NeedValues, BackendFault):
            raise
        except Exception as exc:
            if isinstance(exc, (SystemError, AssertionError, ArithmeticError)) or type(exc).__name__ in {
                "Standard_ProgramError", "Standard_NumericError", "Standard_NullObject"
            }:
                raise BackendFault("geometry", type(exc).__name__, str(exc)) from exc
            raise ReplayError("operation_failed", i, op, str(exc)) from exc
    result_id = document.get("result")
    if result_id is not None:
        if result_id not in objects:
            raise DesignError("Unknown result object.")
        output = objects[result_id]
    try:
        shape, volume = geometry(output)
    except Exception as exc:
        raise BackendFault("geometry", "invalid_geometry", str(exc)) from exc
    exposed = topology_shape(shape) if shape is not None else None
    return Execution(document, objects, output, exposed, volume, shape, histories)


def replay(source):
    journal = os.getenv("CAD_REPLAY_JOURNAL")
    if journal:
        (Path(journal) / "active.json").write_text(json.dumps(source), encoding="utf8")
    final = canonical(source)
    events = source["history"]
    positions = [i for i, e in enumerate(events) if e["op"] != "edit"]
    for i, event in enumerate(events):
        if event["op"] != "edit":
            continue
        prefix = {**source, "history": events[:i]}
        prefix.pop("result", None)
        _execute(canonical(prefix), [p for p in positions if p < i])
        prefix["history"] = events[: i + 1]
        try:
            _execute(canonical(prefix), [p for p in positions if p < i], trigger=i)
        except ReplayError as exc:
            raise ReplayError(exc.status, i, "edit", str(exc)) from exc
    return _execute(final, positions)


def context(history, index=None):
    if index is None:
        index = len(history) - 1
    if not 0 <= index < len(history) or not isinstance(history[index], dict):
        return "start"
    last = history[index]
    receiver = next(
        (
            x
            for x in reversed(history[:index])
            if isinstance(x, dict) and x.get("id") == last.get("on")
        ),
        {},
    )
    return str(receiver.get("op", "root")) + "/" + str(last.get("op", "?"))


def symbolic_view(doc, *, with_aliases=False):
    aliases, ids = {}, {}

    def alias(name):
        return aliases.setdefault(name, f"S{len(aliases)}")

    def token(item):
        if isinstance(item, str) and item.startswith(("$", "-$")):
            return (
                ("-" if item.startswith("-") else "")
                + "$"
                + alias(item.split("$", 1)[1])
            )
        if isinstance(item, str) and item.startswith("@"):
            return "@" + ids.get(item[1:], "unknown")
        if item in PLANES or (
            isinstance(item, str) and re.fullmatch(r"[<>|+%-][XYZ]", item)
        ):
            return item
        if isinstance(item, bool) or item is None:
            return item
        return "TEXT"

    steps = []
    for step in doc["history"]:
        identity = f"F{len(ids)}"
        steps.append(
            {
                "op": step["op"],
                "id": identity,
                "on": ids.get(step.get("on")),
                "args": walk(step.get("args", []), token),
                "kwargs": walk(step.get("kwargs", {}), token),
            }
        )
        ids[step["id"]] = identity
    relations = {}
    for name in list(aliases):
        pending = [name]
        while pending:
            current = pending.pop()
            rel = doc["relations"].get(current)
            if rel and alias(current) not in relations:
                relations[alias(current)] = [
                    rel["kind"],
                    *[alias(a) for a in rel["args"]],
                ]
                pending.extend(rel["args"])
    view = {"history": steps, "relations": relations}
    if doc.get("result") and steps and ids.get(doc["result"]) != steps[-1]["id"]:
        view["result"] = ids.get(doc["result"])
    return (view, aliases) if with_aliases else view
