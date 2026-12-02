"""Inspect an actual STEP/IGES reference and cut an exact planar design section."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.gp import gp_Pln, gp_Dir, gp_Pnt


def read_reference(path):
    path = Path(path)
    readers = {
        ".igs": IGESControl_Reader,
        ".iges": IGESControl_Reader,
        ".stp": STEPControl_Reader,
        ".step": STEPControl_Reader,
    }
    reader = readers[path.suffix.lower()]()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"Could not transfer {path.name} to OCCT")
    shape = cq.Shape.cast(reader.OneShape())
    if not shape.Faces():
        raise ValueError("The source has no faces")
    return shape


def inspect_reference(path, shape):
    box = shape.BoundingBox()
    return {
        "file": Path(path).name,
        "sha256": sha256(Path(path).read_bytes()).hexdigest(),
        "faces": len(shape.Faces()),
        "edges": len(shape.Edges()),
        "solids": len(shape.Solids()),
        "surface_types": dict(Counter(f.geomType() for f in shape.Faces())),
        "curve_types": dict(Counter(e.geomType() for e in shape.Edges())),
        "bounds_m": {
            k: getattr(box, k) / 1000
            for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
        },
    }


def exact_section(shape, axis, position_m):
    index = "XYZ".index(axis.upper())
    point = [0.0, 0.0, 0.0]
    point[index] = 1000 * position_m
    normal = [0.0, 0.0, 0.0]
    normal[index] = 1.0
    builder = BRepAlgoAPI_Section(
        shape.wrapped, gp_Pln(gp_Pnt(*point), gp_Dir(*normal)), False
    )
    builder.Approximation(True)
    builder.Build()
    if not builder.IsDone():
        raise ValueError("OCCT section failed")
    result = cq.Shape.cast(builder.Shape())
    if not result.Edges():
        raise ValueError("Requested plane misses the source surfaces")
    return result
