"""OCC replay of visible Fusion sketch regions and the selected last extrusion."""

import io
import math

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Vec

from history import DesignError
from kernel import boolean, solid_volume, volume


def xyz(p):
    return np.array([p[k] for k in ("x", "y", "z")], dtype=float)


def step_bytes(blob):
    reader = STEPControl_Reader()
    if reader.ReadStream("part.step", io.BytesIO(blob)) != IFSelect_RetDone or reader.TransferRoots() == 0:
        raise DesignError("unreadable STEP")
    shape = reader.OneShape()
    solid_volume(shape)
    return shape


def region_face(sketch, region):
    system = sketch["transform"]
    origin = xyz(system["origin"])
    axes = np.stack([xyz(system[k]) for k in ("x_axis", "y_axis", "z_axis")])
    normal = gp_Dir(*axes[2])

    def point(local):
        return gp_Pnt(*((origin + local @ axes) * 10))  # Public archives store cm.

    def wire(loop):
        cs = loop["profile_curves"]
        if len(cs) == 1 and cs[0]["type"] == "Circle3D":
            c = cs[0]
            axis = gp_Ax2(point(xyz(c["center_point"])), normal)
            curve = gp_Circ(axis, c["radius"] * 10)
            w = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve).Edge()).Wire()
            return w if loop["is_outer"] else TopoDS.Wire_s(w.Reversed())
        segments = []
        for c in cs:
            if c["type"] not in ("Line3D", "Arc3D"):
                raise DesignError("unsupported profile curve")
            a, b = xyz(c["start_point"]), xyz(c["end_point"])
            mid = None
            if c["type"] == "Arc3D":
                u, n = xyz(c["reference_vector"]), xyz(c["normal"])
                theta = (c["start_angle"] + c["end_angle"]) / 2
                mid = xyz(c["center_point"]) + c["radius"] * (
                    u * math.cos(theta) + np.cross(n, u) * math.sin(theta)
                )
            segments.append((a, mid, b))
        if not segments:
            raise DesignError("empty profile loop")
        ordered = [segments.pop(0)]
        while segments:
            tail = ordered[-1][2]
            for i, (a, m, b) in enumerate(segments):
                if np.linalg.norm(tail - a) < 1e-6 or np.linalg.norm(tail - b) < 1e-6:
                    ordered.append((a, m, b) if np.linalg.norm(tail - a) < 1e-6 else (b, m, a))
                    segments.pop(i)
                    break
            else:
                raise DesignError("unconnected loop")
        if np.linalg.norm(ordered[-1][2] - ordered[0][0]) > 1e-6:
            raise DesignError("open loop")
        polygon = np.array([p[:2] for a, m, _ in ordered for p in ([a] if m is None else [a, m])])
        signed = (
            polygon[:, 0] * np.roll(polygon[:, 1], -1) - polygon[:, 1] * np.roll(polygon[:, 0], -1)
        ).sum()
        builder = BRepBuilderAPI_MakeWire()
        for a, m, b in ordered:
            edge = (
                BRepBuilderAPI_MakeEdge(point(a), point(b))
                if m is None
                else BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(point(a), point(m), point(b)).Value())
            )
            builder.Add(edge.Edge())
        if not builder.IsDone():
            raise DesignError("invalid public wire")
        w = builder.Wire()
        return w if (signed > 0) == bool(loop["is_outer"]) else TopoDS.Wire_s(w.Reversed())

    loops = list(region["loops"])
    outer = [loop for loop in loops if loop["is_outer"]]
    if len(outer) != 1:
        raise DesignError("expected one outer wire")
    face = BRepBuilderAPI_MakeFace(gp_Pln(point(np.zeros(3)), normal), wire(outer[0]), True)
    for loop in loops:
        if not loop["is_outer"]:
            face.Add(wire(loop))
    if not face.IsDone() or not BRepCheck_Analyzer(face.Face()).IsValid():
        raise DesignError("invalid public face")
    return face.Face(), axes[2]


def apply_public(current, sketch, cmd, length_mm):
    if cmd[0] == "STOP":
        return current
    _, ref, region, mode, direction, extent, _ = cmd
    if ref != "USE_LAST" or extent != "NEW_LENGTH" or direction not in ("FORWARD", "REVERSE"):
        raise DesignError("unsupported public evaluation command")
    region = list(sketch["profiles"].values())[int(region[1:])]
    face, normal = region_face(sketch, region)
    distance = length_mm if direction == "FORWARD" else -length_mm
    tool = BRepPrimAPI_MakePrism(face, gp_Vec(*(normal * distance))).Shape()
    if mode == "INTERSECT":
        op = BRepAlgoAPI_Common(current, tool)
        if not op.IsDone():
            raise DesignError("intersection failed")
        result = op.Shape()
    else:
        result = boolean(current, tool, join=mode == "JOIN")
    solid_volume(result)
    if abs(volume(current) - volume(result)) < max(1e-7, abs(volume(current)) * 1e-9):
        raise DesignError("no material change")
    return result
