"""Native geometry witnesses for dimension references."""


from collections import defaultdict
from math import pi
import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.Precision import Precision
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopoDS import TopoDS_Iterator
from assembly_constraints import InterfaceError, opening, vec
from cad_sequence import NAME, replay
from history import DesignError
from local_topology import GEOMETRIC_MM as EPS, MM_PER_M
from symbolic import value


def operand(event, index, keyword):
    args = event.get("args", [])
    return args[index] if index < len(args) else event.get("kwargs", {}).get(keyword)


def length_name(doc, ref):
    if (
        not isinstance(ref, str)
        or not ref.startswith("$")
        or not NAME.fullmatch(ref[1:])
        or doc.get("quantities", {}).get(ref[1:]) != "length"
    ):
        raise DesignError("A length slot requires an explicitly typed symbol.")
    return ref[1:]


def seat(body):
    faces = cq.Workplane(obj=body).faces(">Z").vals()
    if len(faces) != 1 or faces[0].geomType() != "PLANE":
        raise DesignError("A reference requires a unique upper planar seat.")
    return faces[0]


def bore_wall(body, rim, port, normal):
    edge_ids = TopTools_IndexedMapOfShape()

    def ids(edges):
        return {edge_ids.Add(edge.wrapped) for edge in edges}

    entrance_edges = ids(rim.Edges())
    faces, boundaries, incidence = [], [], {}
    for face in body.Faces():
        if face.geomType() != "CYLINDER":
            continue
        surface = BRepAdaptor_Surface(face.wrapped).Cylinder()
        axis = surface.Axis()
        if (
            abs(surface.Radius() - port.radius) > EPS
            or np.linalg.norm(np.cross(axis.Direction().Coord(), normal))
            > Precision.Angular_s()
            or np.linalg.norm(
                np.cross(np.asarray(axis.Location().Coord()) - port.center, normal)
            )
            > EPS
        ):
            continue
        face_edges = ids(face.Edges())
        for key in face_edges:
            incidence.setdefault(key, []).append(len(faces))
        faces.append(face)
        boundaries.append(face_edges)
    if not entrance_edges.issubset(incidence):
        return (), set(), edge_ids
    pending = [face for edge in entrance_edges for face in incidence[edge]]
    visited, edges = set(), set()
    while pending:
        index = pending.pop()
        if index in visited:
            continue
        visited.add(index)
        for key in boundaries[index] - edges:
            pending.extend(incidence[key])
        edges.update(boundaries[index])
    wall = [faces[i] for i in visited]
    uses = defaultdict(list)
    for face in wall:
        for wire in face.Wires():
            walk = TopoDS_Iterator(wire.wrapped)
            while walk.More():
                edge = walk.Value()
                uses[edge_ids.FindIndex(edge)].append(edge.Orientation())
                walk.Next()
    boundary = set()
    for key, orientations in uses.items():
        if len(orientations) == 1 and orientations[0] in (
            TopAbs_FORWARD,
            TopAbs_REVERSED,
        ):
            boundary.add(key)
        elif len(orientations) != 2 or set(orientations) != {
            TopAbs_FORWARD,
            TopAbs_REVERSED,
        }:
            return (), set(), edge_ids
    if not entrance_edges.issubset(boundary):
        return (), set(), edge_ids
    return wall, boundary - entrance_edges, edge_ids


def opposite_opening(body, entrance, rim, port):
    normal = vec(entrance.normalAt())
    wall, remaining_boundary, edge_ids = bore_wall(body, rim, port, normal)
    if not wall:
        return False
    possible = []
    for face in body.Faces():
        if face.geomType() != "PLANE":
            continue
        exit_normal = vec(face.normalAt())
        if (
            normal @ exit_normal < 0
            and np.linalg.norm(np.cross(normal, exit_normal)) <= Precision.Angular_s()
        ):
            possible.extend(face.innerWires())
    for wire in possible:
        if {
            edge_ids.FindIndex(edge.wrapped) for edge in wire.Edges()
        } != remaining_boundary:
            continue
        try:
            end = opening(wire)
        except InterfaceError:
            continue
        delta = port.center - end.center
        if (
            delta @ normal > EPS
            and np.linalg.norm(np.cross(delta, normal)) <= EPS
            and np.linalg.norm(end.spine) <= EPS
            and abs(end.radius - port.radius) <= EPS
        ):
            height = float(delta @ normal)
            frame = cq.Plane(origin=tuple(port.center), normal=tuple(-normal))
            bounds = [frame.toLocalCoords(face).BoundingBox() for face in wall]
            if any(box.zmin < -EPS or box.zmax > height + EPS for box in bounds):
                continue
            area = sum(face.Area() for face in wall)
            budget = 2 * pi * EPS * (port.radius + height + EPS)
            if abs(area - 2 * pi * port.radius * height) <= budget:
                return True
    return False


def observe_source(doc, spec):
    if not isinstance(spec, dict):
        raise DesignError("Each symbol source must be a named reference.")
    role = spec.get("role")
    if not isinstance(role, str) or not role.strip():
        raise DesignError("A reference needs its design role.")
    if "travel" in spec:
        name = length_name(doc, spec["travel"])
        if value(doc, "$" + name) <= 0:
            raise DesignError("Declared sliding travel must be positive.")
        return dict(role=role, name=name, measure="travel")
    history, feature = spec.get("history"), spec.get("feature")
    if (
        not isinstance(history, list)
        or not history
        or not isinstance(feature, str)
        or not isinstance(history[-1], dict)
        or feature != history[-1].get("id")
    ):
        raise DesignError("Identify the last cutting feature of the reference body.")
    if "from" in spec:
        index = next(
            (i for i, e in enumerate(doc["history"]) if e.get("id") == spec["from"]),
            None,
        )
        if index is None:
            raise DesignError("Unknown reference construction datum.")
        history = [*doc["history"][: index + 1], *history]
    src = replay({**doc, "history": history, "result": feature})
    by_id = {e["id"]: e for e in src.document["history"]}
    cut = by_id[feature]
    if cut["op"] == "hole":
        measure, origin = "diameter", cut
    elif (
        cut["op"] in ("cutBlind", "cutThruAll")
        and by_id.get(cut.get("on"), {}).get("op") == "circle"
    ):
        measure, origin = "radius", by_id[cut["on"]]
    else:
        raise DesignError("A circular reference needs a traceable hole or circle cut.")
    name = length_name(doc, operand(origin, 0, measure))
    body = cq.Shape.cast(src.construction_shape)
    if len(body.Solids()) != 1:
        raise DesignError("The reference must identify one solid.")
    face = seat(body)
    wires = face.innerWires()
    before = src.objects[origin["on"]].findSolid()
    if seat(before).innerWires() or len(wires) != 1 or before.Volume() <= body.Volume():
        raise DesignError("The named operation must create the isolated upper opening.")
    port = opening(wires[0])
    scale = MM_PER_M if doc.get("units") == "m" else 1
    radius = value(doc, "$" + name) * scale / (2 if measure == "diameter" else 1)
    if (
        abs(radius - port.radius) > EPS
        or any(abs(c) > EPS for c in port.spine)
        or radius <= EPS
    ):
        raise DesignError(
            "The named dimension does not describe this circular opening."
        )
    # Probe the entire usable aperture through the solid's complete depth.
    radius -= EPS
    direction = -vec(face.normalAt())
    depth = body.BoundingBox().DiagonalLength + 2 * EPS
    probe = cq.Solid.makeCylinder(
        radius, depth, tuple(port.center - EPS * direction), tuple(direction)
    )
    obstruction = body.intersect(probe).Solids()
    state = (
        "blind"
        if obstruction
        else "through"
        if opposite_opening(body, face, wires[0], port)
        else "unverified_exit"
    )
    return dict(
        role=role,
        name=name,
        measure=measure,
        op=cut["op"],
        observed=state,
    )


def sources_for(doc):
    specs = doc.get("symbol_sources", [])
    if not isinstance(specs, list):
        raise DesignError("The symbol sources must be a list.")
    return [observe_source(doc, s) for s in specs]
