"""Material and cylinder witnesses for a pipe passage."""


import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder


def metal_at(shape, point):
    return any(s.isInside(cq.Vector(*point), 0.001) for s in shape.Solids())


def actual_cylinder(shape, center, expected_radius):
    """Find a cylindrical B-rep face on the specified full-scale transverse penetration."""
    choices = []
    for f in shape.Faces():
        s = BRepAdaptor_Surface(f.wrapped)
        if s.GetType() != GeomAbs_Cylinder:
            continue
        c = s.Cylinder()
        if abs(c.Axis().Direction().X()) < 0.999999:
            continue
        anchor = c.Location()
        eccentricity = np.hypot(anchor.Y() - center[1], anchor.Z() - center[2])
        bb = f.BoundingBox()
        if bb.xmin - 0.02 <= center[0] <= bb.xmax + 0.02 and eccentricity <= 1:
            choices.append(
                (abs(c.Radius() - expected_radius), c.Radius(), eccentricity, bb.xlen)
            )
    return min(choices) if choices else None
