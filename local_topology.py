from itertools import combinations
import io
import json
from math import dist, isfinite
import zipfile

from OCP.Adaptor3d import Adaptor3d_CurveOnSurface
from OCP.Bnd import Bnd_Box
from OCP.BndLib import BndLib_Add3dCurve
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GeomLib import GeomLib_CheckCurveOnSurface
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SOLID,
    TopAbs_SHELL,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS, TopoDS_Shape


MM_PER_M = 1000
GEOMETRIC_M = 1e-8
TOPOLOGICAL_M = 1e-5
LIMIT_M = 500
GEOMETRIC_MM = GEOMETRIC_M * MM_PER_M
TOPOLOGICAL_MM = TOPOLOGICAL_M * MM_PER_M
DOMAIN_MM = LIMIT_M * MM_PER_M


def bounds_mm(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        return ()
    bounds = box.Get()
    if not all(isfinite(v) and -DOMAIN_MM <= v <= DOMAIN_MM for v in bounds):
        raise ValueError(
            "The trimmed geometry exceeds the closed coordinate domain [-500, 500] m."
        )
    return bounds


def mapped(shape, kind):
    result = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, result)
    return result


def children(shape, kind):
    it = TopExp_Explorer(shape, kind)
    while it.More():
        yield it.Current()
        it.Next()


def check_domain(shape, seen=None):
    if seen is not None and shape in seen:
        return shape
    enclosure = Bnd_Box()
    BRepBndLib.Add_s(shape, enclosure, False)
    if not enclosure.IsVoid() and not all(
        -DOMAIN_MM <= x <= DOMAIN_MM for x in enclosure.Get()
    ):
        bounds_mm(shape)
    if seen is not None:
        seen.add(shape)
    return shape


def prepare(shape):
    check_domain(shape)
    ShapeFix_ShapeTolerance().LimitTolerance(shape, TOPOLOGICAL_MM, 0.0)
    return shape


def topology_shape(geometry):
    return prepare(BRepBuilderAPI_Copy(geometry, False, False).Shape())


def index_shape(shape):
    edges = mapped(shape, TopAbs_EDGE)
    faces = mapped(shape, TopAbs_FACE)
    vertices = mapped(shape, TopAbs_VERTEX)
    fins = {i: [] for i in range(1, edges.Extent() + 1)}
    loops = []
    for fi in range(1, faces.Extent() + 1):
        face = TopoDS.Face_s(faces.FindKey(fi))
        for wire in children(face, TopAbs_WIRE):
            walk = BRepTools_WireExplorer(TopoDS.Wire_s(wire), face)
            uses = []
            while walk.More():
                edge = walk.Current()
                idx = edges.FindIndex(edge)
                pcurve = BRepAdaptor_Curve2d(edge, face)
                lo, hi = pcurve.FirstParameter(), pcurve.LastParameter()
                uses.append(
                    {
                        "edge": idx,
                        "sense": edge.Orientation().name,
                        "native_range": [lo, hi],
                        "native_uv_start": list(pcurve.Value(lo).Coord()),
                        "native_uv_end": list(pcurve.Value(hi).Coord()),
                    }
                )
                fins[idx].append((face, edge))
                walk.Next()
            if len(uses) != sum(1 for _ in children(wire, TopAbs_EDGE)):
                raise ValueError("Incomplete traversal of face loop.")
            loops.append({"face": fi, "fins": uses})
    return edges, faces, vertices, fins, loops


def max_distance(curve, fin):
    analysis = GeomLib_CheckCurveOnSurface(curve)
    analysis.Perform(fin)
    if not analysis.IsDone() or not isfinite(analysis.MaxDistance()):
        raise ValueError("Unable to measure a curve-on-surface deviation.")
    return analysis.MaxDistance()


def edge_measure(edge, uses):
    fins = [
        Adaptor3d_CurveOnSurface(BRepAdaptor_Curve2d(e, f), BRepAdaptor_Surface(f))
        for f, e in uses
    ]
    if not fins:
        return 0.0, 0.0
    if not BRep_Tool.SameParameter_s(edge) or not BRep_Tool.SameRange_s(edge):
        raise ValueError(
            "Edge requires explicit same-parameter reconstruction before certification."
        )
    if BRep_Tool.Degenerated_s(edge):
        vertex = TopExp.FirstVertex_s(edge)
        p = BRep_Tool.Pnt_s(vertex).Coord()
        radius = 0.0
        for fin in fins:
            box = Bnd_Box()
            BndLib_Add3dCurve.AddOptimal_s(fin, GEOMETRIC_MM, box)
            a, b, c, x, y, z = box.Get()
            radius = max(
                radius,
                dist(
                    p,
                    tuple(
                        max((lo, hi), key=lambda v: abs(v - center))
                        for lo, hi, center in zip((a, b, c), (x, y, z), p)
                    ),
                ),
            )
        return radius, 2 * radius
    curve = BRepAdaptor_Curve(edge)
    deviation = max(max_distance(curve, fin) for fin in fins)
    gap = max((max_distance(a, b) for a, b in combinations(fins, 2)), default=0.0)
    return deviation, gap


def local_tolerance(receiver, budget_mm):
    import cadquery as cq

    if (
        not isinstance(receiver, cq.Workplane)
        or not isfinite(budget_mm)
        or budget_mm < TOPOLOGICAL_MM
    ):
        raise ValueError(
            "Select edges and specify a local tolerance of at least 1e-5 m."
        )
    selected = receiver.vals()
    if not selected or any(not isinstance(s, cq.Edge) for s in selected):
        raise ValueError("localTolerance requires an explicit edge selection.")
    owner = receiver.findSolid()
    copier = BRepBuilderAPI_Copy(owner.wrapped, True, False)
    detached = check_domain(copier.Shape())
    edges, _, _, fins, _ = index_shape(detached)
    builder = BRep_Builder()
    for source in selected:
        edge = TopoDS.Edge_s(copier.ModifiedShape(source.wrapped))
        idx = edges.FindIndex(edge)
        if not idx:
            raise ValueError("Selected edge is not part of the current body.")
        maximum, gap = edge_measure(edge, fins[idx])
        required = max(
            maximum,
            gap,
            BRep_Tool.Tolerance_s(edge),
            *(BRep_Tool.Tolerance_s(face) for face, _ in fins[idx]),
        )
        if required > budget_mm:
            raise ValueError(
                "Edge or face-use deviation exceeds the requested local tolerance."
            )
        builder.UpdateEdge(edge, budget_mm)
        for v in children(edge, TopAbs_VERTEX):
            vertex = TopoDS.Vertex_s(v)
            residual = 0.0
            if not BRep_Tool.Degenerated_s(edge):
                t = BRep_Tool.Parameter_s(vertex, edge)
                residual = BRep_Tool.Pnt_s(vertex).Distance(
                    BRepAdaptor_Curve(edge).Value(t)
                )
            builder.UpdateVertex(
                vertex, max(BRep_Tool.Tolerance_s(vertex), budget_mm + residual)
            )
    if not BRepCheck_Analyzer(detached).IsValid():
        raise ValueError("Invalid B-rep after local tolerance update.")
    return receiver.newObject([cq.Shape.cast(detached)])


def apply_object(obj, seen=None):
    import cadquery as cq

    def check_point(point):
        if any(not isfinite(x) or abs(x) > DOMAIN_MM for x in point):
            raise ValueError("Point outside the modelling domain.")

    if isinstance(obj, cq.Vector):
        check_point(obj.toTuple())
    elif isinstance(obj, cq.Plane):
        check_point(obj.origin.toTuple())
    elif isinstance(obj, cq.Location):
        check_point(obj.toTuple()[0])
    elif isinstance(obj, cq.Workplane):
        check_point(obj.plane.origin.toTuple())
        for value in obj.vals():
            if isinstance(value, cq.Shape):
                check_domain(value.wrapped, seen)
            elif isinstance(value, cq.Vector):
                check_point(value.toTuple())
            elif isinstance(value, cq.Location):
                check_point(value.toTuple()[0])
    elif isinstance(obj, cq.Shape):
        check_domain(obj.wrapped, seen)
    elif isinstance(obj, cq.Sketch):
        for shape in obj:
            if isinstance(shape, cq.Shape):
                check_domain(shape.wrapped, seen)
    return obj


def topology(shape):
    bounds = bounds_mm(shape)
    edges, faces, vertices, fins, loops = index_shape(shape)
    for entries, cast in ((faces, TopoDS.Face_s), (vertices, TopoDS.Vertex_s)):
        for i in range(1, entries.Extent() + 1):
            tol = BRep_Tool.Tolerance_s(cast(entries.FindKey(i)))
            if not isfinite(tol) or tol < TOPOLOGICAL_MM:
                raise ValueError("Face or vertex outside the local tolerance contract.")
    rows = []
    for i in range(1, edges.Extent() + 1):
        edge = TopoDS.Edge_s(edges.FindKey(i))
        deviation, gap = edge_measure(edge, fins[i])
        tol = BRep_Tool.Tolerance_s(edge)
        if max(deviation, gap) > tol:
            raise ValueError(f"Edge {i} exceeds its stored local tolerance.")
        if tol < TOPOLOGICAL_MM:
            raise ValueError("Edge below the topology tolerance floor.")
        rows.append(
            {
                "id": i,
                "tolerance_m": tol / MM_PER_M,
                "curve_deviation_m": deviation / MM_PER_M,
                "geometrically_regular": max(deviation, gap) <= GEOMETRIC_MM,
                "fin_gap_m": gap / MM_PER_M,
                "vertices": [
                    vertices.FindIndex(v) for v in children(edge, TopAbs_VERTEX)
                ],
            }
        )
    shells = mapped(shape, TopAbs_SHELL)
    return {
        "format": "gcad-topology/1",
        "units": "m",
        "native_units": "mm",
        "geometric_precision_m": GEOMETRIC_M,
        "topology_floor_m": TOPOLOGICAL_M,
        "axis_limit_m": LIMIT_M,
        "bounds_m": [v / MM_PER_M for v in bounds],
        "edges": rows,
        "loops": loops,
        "faces": [
            {
                "id": i,
                "tolerance_m": BRep_Tool.Tolerance_s(TopoDS.Face_s(faces.FindKey(i)))
                / MM_PER_M,
            }
            for i in range(1, faces.Extent() + 1)
        ],
        "vertices": [
            {
                "id": i,
                "point_m": [
                    x / MM_PER_M
                    for x in BRep_Tool.Pnt_s(
                        TopoDS.Vertex_s(vertices.FindKey(i))
                    ).Coord()
                ],
                "tolerance_m": BRep_Tool.Tolerance_s(
                    TopoDS.Vertex_s(vertices.FindKey(i))
                )
                / MM_PER_M,
            }
            for i in range(1, vertices.Extent() + 1)
        ],
        "shells": [
            [faces.FindIndex(f) for f in children(shells.FindKey(i), TopAbs_FACE)]
            for i in range(1, shells.Extent() + 1)
        ],
        "regions": [
            {
                "material": True,
                "shell_uses": [
                    {"shell": shells.FindIndex(s), "sense": s.Orientation().name}
                    for s in children(body, TopAbs_SHELL)
                ],
            }
            for body in children(shape, TopAbs_SOLID)
        ],
        "bodies": [
            [shells.FindIndex(s) for s in children(body, TopAbs_SHELL)]
            for body in children(shape, TopAbs_SOLID)
        ],
    }


def save(shape, path, history=None):
    buffer = io.BytesIO()
    BRepTools.Write_s(shape, buffer)
    brep = buffer.getvalue()
    stored = TopoDS_Shape()
    BRepTools.Read_s(stored, io.BytesIO(brep), BRep_Builder())
    manifest = topology(stored)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("shape.brep", brep)
        archive.writestr("topology.json", json.dumps(manifest))
        if history is not None:
            archive.writestr("history.json", json.dumps(history))


def load(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("topology.json"))
        if manifest.get("format") != "gcad-topology/1":
            raise ValueError("Unknown topology format.")
        shape = TopoDS_Shape()
        BRepTools.Read_s(shape, io.BytesIO(archive.read("shape.brep")), BRep_Builder())
        if (
            shape.IsNull()
            or not BRepCheck_Analyzer(shape).IsValid()
            or topology(shape) != manifest
        ):
            raise ValueError("Native geometry and topology manifest disagree.")
        return shape
