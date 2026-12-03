"""Bounded symbolic observations of the executed prefix for the CAD policy."""

from math import isfinite
from hashlib import sha256
from pathlib import Path

import cadquery as cq
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BOPAlgo import BOPAlgo_GlueEnum
from OCP.GeomAbs import GeomAbs_C0, GeomAbs_Plane
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Vec

from local_topology import GEOMETRIC_MM, MM_PER_M, TOPOLOGICAL_MM, mapped
from symbolic import value


SCHEMA = "occt-prefix/1"
EDGE_LIMIT = 6
TOKEN_LIMIT = 80
BOOLEANS = {
    "cut": BRepAlgoAPI_Cut,
    "fuse": BRepAlgoAPI_Fuse,
    "intersect": BRepAlgoAPI_Common,
}


def contract_hash():
    return sha256(Path(__file__).read_text(encoding="utf8").encode("utf8")).hexdigest()


def body_clearance(solids):
    boxes = []
    for solid in solids:
        box = Bnd_Box()
        BRepBndLib.Add_s(solid, box, False)
        boxes.append(box)
    if boxes[0].Distance(boxes[1]) > TOPOLOGICAL_MM:
        return "BOX_GAP_ABOVE_FLOOR"
    distance = BRepExtrema_DistShapeShape(*solids)
    if not distance.IsDone() or not distance.NbSolution():
        return "UNRESOLVED"
    if distance.InnerSolution():
        return "INTERIOR_OVERLAP"
    gap = distance.Value()
    if not isfinite(gap):
        return "UNRESOLVED"
    if gap <= GEOMETRIC_MM:
        return "AT_GEOMETRIC_PRECISION"
    if abs(gap - TOPOLOGICAL_MM) <= GEOMETRIC_MM:
        return "AT_TOPOLOGICAL_THRESHOLD"
    return "GAP_WITHIN_FLOOR" if gap < TOPOLOGICAL_MM else "GAP_ABOVE_FLOOR"


def native_boolean(receiver, op, *tools, tol=None, glue=False):
    builder = BOOLEANS[op]()
    if tol:
        builder.SetFuzzyValue(tol)
    if glue:
        builder.SetGlue(BOPAlgo_GlueEnum.BOPAlgo_GlueShift)
    builder.SetToFillHistory(True)
    result = receiver._bool_op((receiver,), tools, builder)
    flags = [
        s
        for s, flag in (
            ("GENERATED", builder.HasGenerated()),
            ("MODIFIED", builder.HasModified()),
            ("DELETED", builder.HasDeleted()),
        )
        if flag
    ]
    for role, shape in [("BASE", receiver), *(("TOOL", s) for s in tools)]:
        faces = shape.Faces()
        if len(faces) > EDGE_LIMIT:
            flags.append(role + ".HISTORY_PARTIAL")
        for face in faces[:EDGE_LIMIT]:
            if builder.IsDeleted(face.wrapped):
                flags.append(role + ".FACE.DELETED")
            for relation, method in (
                ("GENERATED", builder.Generated),
                ("MODIFIED", builder.Modified),
            ):
                for successor in method(face.wrapped):
                    flags.append(
                        role
                        + ".FACE."
                        + relation
                        + "."
                        + successor.ShapeType().name.removeprefix("TopAbs_")
                    )
    return result, tuple(sorted(set(flags or ["NO_CHANGE_REPORTED"])))


def tangent_state(edge, faces):
    if BRep_Tool.Degenerated_s(edge):
        return "DEGENERATE"
    if len(faces) != 2:
        return {0: "NO_FACE", 1: "BOUNDARY"}.get(len(faces), "NONMANIFOLD")
    first, second = faces
    length = cq.Edge(edge).Length()
    budget = max(
        TOPOLOGICAL_MM,
        BRep_Tool.Tolerance_s(edge),
        *(BRep_Tool.Tolerance_s(f) for f in faces),
    )
    if (
        length <= budget
        or not BRep_Tool.SameParameter_s(edge)
        or not BRep_Tool.SameRange_s(edge)
    ):
        return "UNRESOLVED"
    curves = [BRepAdaptor_Curve2d(edge, f) for f in faces]
    surfaces = [BRepAdaptor_Surface(f) for f in faces]
    lo = max(c.FirstParameter() for c in curves)
    hi = min(c.LastParameter() for c in curves)
    if not isfinite(lo) or not isfinite(hi) or hi <= lo:
        return "UNRESOLVED"
    planar = all(s.GetType() == GeomAbs_Plane for s in surfaces)
    results = []
    for fraction in (0.5,) if planar else (0.25, 0.5, 0.75):
        normals = []
        for c, s in zip(curves, surfaces):
            uv = c.Value(lo + (hi - lo) * fraction)
            du, dv = gp_Vec(), gp_Vec()
            s.D1(uv.X(), uv.Y(), gp_Pnt(), du, dv)
            normal = du.Crossed(dv)
            if normal.SquareMagnitude() == 0:
                return "UNRESOLVED"
            normal.Normalize()
            normals.append(normal)
        results.append(normals[0].CrossMagnitude(normals[1]) * length <= budget)
    if planar:
        return "PLANAR_NEAR" if results[0] else "PLANAR_TRANSVERSE"
    return (
        "SAMPLED_NEAR"
        if all(results)
        else "SAMPLED_MIXED"
        if any(results)
        else "SAMPLED_TRANSVERSE"
    )


def kernel_state(execution):
    from cad_sequence import symbolic_view

    doc = execution.document
    view, aliases = symbolic_view(doc, with_aliases=True)
    obj = execution.result
    groups = {
        name: set()
        for name in (
            "TARGET",
            "CONSTRAINT",
            "SOLVER",
            "TRACE",
            "TOL",
            "CONTACT",
            "DIM",
            "BODY",
            "EDGE",
        )
    }

    def add(group, item):
        groups[group].add(group + "." + item)

    add(
        "TARGET",
        type(obj).__name__
        if isinstance(obj, (cq.Shape, cq.Workplane, cq.Sketch))
        else "OTHER",
    )
    active = doc.get("result") or (doc["history"][-1]["id"] if doc["history"] else None)
    steps = {s["id"]: s for s in doc["history"]}
    chain = []
    while active in steps:
        chain.append(active)
        active = steps[active].get("on")
    for key in chain:
        step = steps[key]
        if step["op"] in {"first", "last", "item"}:
            parent = execution.objects.get(step.get("on"))
            if isinstance(parent, cq.Workplane) and parent.size() > 1:
                add("TRACE", "POSITIONAL_FROM_MULTIPLE")
    trace = next(
        (execution.native_history[k] for k in chain if k in execution.native_history),
        None,
    )
    for signal in trace or ("BUILDER_HISTORY_UNKNOWN",):
        add("TRACE", signal)
    for symbol, relation in view["relations"].items():
        add(
            "CONSTRAINT",
            "SYMBOL." + symbol + "." + relation[0] + "." + ".".join(relation[1:]),
        )
    sketches = [
        execution.objects[k]
        for k in chain
        if isinstance(execution.objects[k], cq.Sketch)
    ]
    if isinstance(obj, cq.Workplane):
        sketches += [s for s in obj.vals() if isinstance(s, cq.Sketch)]
    if sketches:
        sketch = sketches[0]
        tags = {}
        for c in sketch._constraints:
            participants = [tags.setdefault(t, "G" + str(len(tags))) for t in c.tags]
            add("CONSTRAINT", "SKETCH." + c.kind + "." + ".".join(participants))
        for key in reversed(chain):
            event = steps[key]
            args = event.get("args", [])
            if (
                event["op"] == "constrain"
                and len(args) in (3, 4)
                and all(isinstance(t, str) and t in tags for t in args[:-2])
            ):
                param = args[-1]
                if (
                    isinstance(param, str)
                    and param.startswith(("$", "-$"))
                    and param.split("$", 1)[1] in aliases
                ):
                    add(
                        "CONSTRAINT",
                        "BINDS."
                        + str(args[-2])
                        + "."
                        + ".".join(tags[t] for t in args[:-2])
                        + "."
                        + aliases[param.split("$", 1)[1]],
                    )
        # CadQuery exposes optimizer status separately from the geometric constraint residual.
        if not sketch._solve_status:
            add(
                "SOLVER",
                "CADQUERY.UNSOLVED"
                if sketch._constraints
                else "CADQUERY.UNCONSTRAINED",
            )
        else:
            code = sketch._solve_status.get("status")
            add(
                "SOLVER",
                "CADQUERY."
                + {
                    1: "SUCCESS",
                    2: "STOP_VALUE",
                    3: "FUNCTION_TOL",
                    4: "VARIABLE_TOL",
                    5: "EVALUATION_LIMIT",
                    6: "TIME_LIMIT",
                }.get(
                    code,
                    "FAILED"
                    if isinstance(code, int) and code < 0
                    else "UNKNOWN_STATUS",
                ),
            )
        add("SOLVER", "RESIDUAL_UNKNOWN")
    else:
        add("SOLVER", "UNOBSERVED")
    selected = obj.vals() if isinstance(obj, cq.Workplane) else [obj]
    selection = [s for s in selected if isinstance(s, cq.Shape)]
    for s in selection:
        add("TARGET", s.ShapeType())
    add(
        "TARGET",
        "EMPTY" if not selected else "SINGLE" if len(selected) == 1 else "MULTIPLE",
    )
    if isinstance(obj, cq.Workplane):
        add("TARGET", "PENDING_WIRE" if obj.ctx.pendingWires else "NO_PENDING_WIRE")
        add("TARGET", "PENDING_EDGE" if obj.ctx.pendingEdges else "NO_PENDING_EDGE")
    native = execution.construction_shape
    if native is not None:
        solids = mapped(native, TopAbs_SOLID)
        count = solids.Extent()
        add(
            "BODY",
            "NO_SOLID"
            if not count
            else "ONE_SOLID"
            if count == 1
            else "MULTIPLE_SOLIDS",
        )
        if count == 2:
            try:
                add(
                    "CONTACT",
                    "BODY_PAIR."
                    + body_clearance([solids.FindKey(1), solids.FindKey(2)]),
                )
            except (RuntimeError, ValueError):
                add("CONTACT", "BODY_PAIR.UNRESOLVED")
    else:
        add("BODY", "NO_GEOMETRY")
    edges = [s for s in selection if isinstance(s, cq.Edge)]
    if (
        not edges
        and len(selection) == 1
        and isinstance(
            selection[0], (cq.Face, cq.Solid, cq.Compound, cq.Shell, cq.Wire)
        )
    ):
        edges = selection[0].Edges()
    if len(edges) > EDGE_LIMIT:
        add("TARGET", "EDGE_SCOPE_PARTIAL")
        edges.sort(key=lambda s: BRep_Tool.Tolerance_s(s.wrapped), reverse=True)
    edges = edges[:EDGE_LIMIT]
    if edges and native is not None:
        ancestors = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(native, TopAbs_EDGE, TopAbs_FACE, ancestors)
        lengths = {}
        length_slots = {
            "box": (0, 1, 2),
            "rect": (0, 1),
            "circle": (0,),
            "fillet": (0,),
            "chamfer": (0, 1),
            "hole": (0, 1),
            "cylinder": (0, 1),
            "extrude": (0,),
            "localTolerance": (0,),
        }
        inferred = set()
        for step in doc["history"]:
            args = step.get("args", [])
            for position in length_slots.get(step["op"], ()):
                if (
                    position < len(args)
                    and isinstance(args[position], str)
                    and args[position].startswith(("$", "-$"))
                ):
                    inferred.add(args[position].split("$", 1)[1])
        for name, alias in aliases.items():
            if (
                doc.get("quantities", {}).get(
                    name, "length" if name in inferred else None
                )
                == "length"
            ):
                try:
                    lengths[alias] = abs(value(doc, "$" + name)) * (
                        MM_PER_M if doc.get("units") == "m" else 1
                    )
                except ValueError:
                    continue
        parents = next(
            (
                execution.objects[k]
                for k in chain[1:]
                if isinstance(execution.objects[k], (cq.Workplane, cq.Shape))
            ),
            None,
        )
        sources = parents.vals() if isinstance(parents, cq.Workplane) else [parents]
        maps = [
            mapped(s.wrapped, TopAbs_EDGE) for s in sources if isinstance(s, cq.Shape)
        ]
        for index, s in enumerate(edges):
            edge = s.wrapped
            geom = s.geomType()
            alias = "E" + str(index)
            used = []
            if ancestors.Contains(edge):
                for face in ancestors.FindFromKey(edge):
                    if not any(face.IsSame(f) for f in used):
                        used.append(TopoDS.Face_s(face))
            if any(BRep_Tool.IsClosed_s(edge, f) for f in used):
                add("CONTACT", "SEAM." + geom)
            try:
                if len(used) == 2 and BRep_Tool.Continuity_s(edge, *used) != GeomAbs_C0:
                    add("CONTACT", geom + ".REPORTED_G1_OR_HIGHER")
                contact = tangent_state(edge, used)
            except (RuntimeError, ValueError):
                contact = "UNRESOLVED"
            add("CONTACT", geom + "." + contact)
            raised = BRep_Tool.Tolerance_s(edge) > TOPOLOGICAL_MM
            add("TOL", "EDGE_RAISED" if raised else "EDGE_AT_POLICY_FLOOR")
            retained = any(m.Contains(edge) for m in maps)
            if retained:
                add("TRACE", "PARENT_EDGE_PRESERVED")
            add(
                "EDGE",
                ".".join(
                    (
                        alias,
                        geom,
                        contact,
                        "RAISED" if raised else "FLOOR",
                        "PRESERVED" if retained else "ORIGIN_UNKNOWN",
                    )
                ),
            )
            if lengths:
                measured = [("LENGTH", s.Length())]
                if geom == "CIRCLE":
                    measured.append(("RADIUS", s.radius()))
                for role, metric in measured:
                    for symbol, reference in lengths.items():
                        relation = (
                            "EQUAL"
                            if abs(metric - reference) <= GEOMETRIC_MM
                            else "LESS"
                            if metric < reference
                            else "GREATER"
                        )
                        add("DIM", role + "." + relation + "." + symbol)
                        if relation == "EQUAL":
                            add("DIM", alias + "." + role + ".EQUAL." + symbol)
    # Give each source a place before allocating the remaining context to frequent kinds.
    ordered = [sorted(items) for items in groups.values()]
    tokens = [
        items[i]
        for i in range(max(map(len, ordered), default=0))
        for items in ordered
        if i < len(items)
    ]
    if len(tokens) > TOKEN_LIMIT:
        tokens = tokens[: TOKEN_LIMIT - 1] + ["STATE.PARTIAL"]
    return tokens
