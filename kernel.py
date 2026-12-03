from dataclasses import dataclass
from functools import lru_cache, cached_property
from math import isfinite
from threading import Lock

import slvs
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GProp import GProp_GProps
from OCP.Precision import Precision
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from native_faults import component
from history import DesignError, group_holes, members, resolve


_sketch_lock = Lock()


def solved():
    status, failed = slvs.solve_sketch(2, True)
    if status["result"] != slvs.ResultFlag.OKAY or status["dof"] != 0:
        raise DesignError(f"Unsolved sketch: {status}, constraints {failed}.")


@lru_cache(maxsize=512)
def rectangle(x, y, length, width):
    with component("constraints"), _sketch_lock:
        slvs.clear_sketch()
        plane = slvs.add_base_2d(1)
        x0, y0 = x - length / 2, y - width / 2
        guesses = [
            (x0, y0),
            (x0 + length * 0.96, y0),
            (x0 + length, y0 + width * 0.97),
            (x0, y0 + width * 0.98),
        ]
        points = [slvs.add_point_2d(2, a, b, plane) for a, b in guesses]
        lines = [slvs.add_line_2d(2, p, points[(i + 1) % 4], plane) for i, p in enumerate(points)]
        slvs.dragged(2, points[0], plane)
        for i, line in enumerate(lines):
            (slvs.horizontal if i % 2 == 0 else slvs.vertical)(2, line, plane)
        slvs.distance(2, points[0], points[1], length, plane)
        slvs.distance(2, points[1], points[2], width, plane)
        solved()
        return tuple(tuple(slvs.get_param_value(h) for h in p["param"][:2]) for p in points)


@lru_cache(maxsize=1024)
def circle(x, y, radius):
    with component("constraints"), _sketch_lock:
        slvs.clear_sketch()
        plane = slvs.add_base_2d(1)
        normal = slvs.add_normal_3d(1, 1, 0, 0, 0)
        point = slvs.add_point_2d(2, x, y, plane)
        slvs.dragged(2, point, plane)
        dimension = slvs.add_distance(2, 0.95 * radius, plane)
        entity = slvs.add_circle(2, normal, point, dimension, plane)
        slvs.diameter(2, entity, 2 * radius)
        solved()
        return tuple(slvs.get_param_value(h) for h in (*point["param"][:2], dimension["param"][0]))


def rectangular_prism(x, y, length, width, z, height):
    wire = BRepBuilderAPI_MakePolygon()
    for a, b in rectangle(x, y, length, width):
        wire.Add(gp_Pnt(a, b, z))
    wire.Close()
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape()


def cylinder(x, y, radius, z, height):
    a, b, r = circle(x, y, radius)
    axis = gp_Ax2(gp_Pnt(a, b, z), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeCylinder(axis, r, height).Shape()


def boolean(left, right, *, join=False):
    operation = (BRepAlgoAPI_Fuse if join else BRepAlgoAPI_Cut)(left, right)
    if not operation.IsDone() or operation.Shape().IsNull():
        raise DesignError("OCCT Boolean operation failed.")
    return operation.Shape()


def volume(shape):
    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, properties)
    value = properties.Mass()
    if not isfinite(value):
        raise DesignError("OCCT returned a nonfinite volume.")
    return value


def solid_volume(shape):
    from local_topology import check_domain
    check_domain(shape)
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    if not solids.More() or not BRepCheck_Analyzer(shape).IsValid():
        raise DesignError("A valid solid is required.")
    solids.Next()
    if solids.More():
        raise DesignError("The operation split the part into disconnected solids.")
    value = volume(shape)
    if value <= 1e-8:
        raise DesignError("The part has no positive solid volume.")
    return value


@dataclass
class State:
    geometry: TopoDS_Shape
    plate: dict
    bosses: dict
    top: float
    volume: float

    @cached_property
    def shape(self):
        from local_topology import topology_shape
        return topology_shape(self.geometry)


def make_plate(feature):
    t = feature["thickness"]
    shape = rectangular_prism(0, 0, feature["length"], feature["width"], 0, t)
    return State(shape, feature, {}, t, solid_volume(shape))


def on_plate(plate, x, y, half_x, half_y):
    if abs(x) + half_x >= plate["length"] / 2 or abs(y) + half_y >= plate["width"] / 2:
        raise DesignError("The feature must fit inside the plate outline.")


def advance(state, feature, *, require_effect=True):
    plate = state.plate
    t = plate["thickness"]
    top, bosses = state.top, state.bosses
    kind = feature["op"]
    if kind == "boss":
        x, y, r, h = (feature[k] for k in ("x", "y", "radius", "height"))
        on_plate(plate, x, y, r, r)
        shape = boolean(state.geometry, cylinder(x, y, r, t, h), join=True)
        bosses = {**bosses, feature["id"]: feature}
        top = max(top, t + h)
    elif kind == "pocket":
        x, y, length, width, depth = (feature[k] for k in ("x", "y", "length", "width", "depth"))
        on_plate(plate, x, y, length / 2, width / 2)
        if depth >= t:
            raise DesignError("A blind pocket must leave a floor.")
        tool = rectangular_prism(x, y, length, width, t, -depth)
        shape = boolean(state.geometry, tool)
    elif kind in ("hole", "holes", "bore"):
        tools = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(tools)
        for item in members(feature):
            if kind == "bore":
                boss = bosses.get(item["on"])
                if boss is None or item["radius"] >= boss["radius"]:
                    raise DesignError("A bore needs an earlier boss and a smaller radius.")
                x, y = boss["x"], boss["y"]
            else:
                x, y = item["x"], item["y"]
            r = item["radius"]
            on_plate(plate, x, y, r, r)
            builder.Add(tools, cylinder(x, y, r, -1, top + 2))
        shape = boolean(state.geometry, tools)
    else:
        raise DesignError(f"Cannot apply {kind!r} to an existing body.")
    value = solid_volume(shape)
    if require_effect and abs(value - state.volume) <= max(1e-7, state.volume * 1e-10):
        raise DesignError("The operation adds or removes no measurable material.")
    return State(shape, plate, bosses, top, value)


def replay(operations, *, require_effect=False):
    state = make_plate(operations[0])
    for feature in operations[1:]:
        state = advance(state, feature, require_effect=require_effect)
    return state


def replay_events(events, *, require_effect=False):
    feature_tree, by_id = [], {}
    state = None
    for event in events:
        if event["op"] == "edit":
            by_id[event["target"]].update({k: v for k, v in event.items() if k not in ("op", "target")})
            state = replay(feature_tree, require_effect=require_effect)
        else:
            for item in members(event):
                feature = item.copy()
                feature_tree.append(feature)
                by_id[feature["id"]] = feature
                state = (
                    make_plate(feature)
                    if state is None
                    else advance(state, feature, require_effect=require_effect)
                )
    return state


def difference(a, b):
    pieces = (boolean(a, b), boolean(b, a))
    if not all(BRepCheck_Analyzer(shape).IsValid() for shape in pieces):
        raise DesignError("OCCT could not certify the Boolean difference.")
    left, right = (abs(volume(shape)) for shape in pieces)
    surface = GProp_GProps()
    BRepGProp.SurfaceProperties_s(a, surface)
    area_a = surface.Mass()
    BRepGProp.SurfaceProperties_s(b, surface)
    tolerance = (area_a + surface.Mass()) * Precision.Confusion_s()
    return {
        "raw_only_mm3": left,
        "simplified_only_mm3": right,
        "tolerance_mm3": tolerance,
        "equivalent": left + right <= tolerance,
    }


def simplify(events, *, require_effect=False):
    flat = resolve(events)
    proposed = group_holes(flat)
    original = replay_events(events, require_effect=require_effect)
    rebuilt = replay(proposed, require_effect=require_effect)
    proof = difference(original.geometry, rebuilt.geometry)
    if not proof["equivalent"]:
        raise DesignError(f"History rewrite failed the OCCT comparison: {proof}")
    return proposed, rebuilt, proof


def write_step(shape, path):
    writer = STEPControl_Writer()
    if (
        writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone
        or writer.Write(str(path)) != IFSelect_RetDone
    ):
        raise DesignError(f"STEP export failed: {path}")


def read_step(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() == 0:
        raise DesignError(f"STEP import failed: {path}")
    shape = reader.OneShape()
    solid_volume(shape)
    return shape
