import base64
from hashlib import sha256
import io
from math import isfinite

REFERENCE_LENGTH_MM = 1e-8 * 1000


def native_shape(blob):
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    shape = TopoDS_Shape()
    BRepTools.Read_s(shape, io.BytesIO(blob), BRep_Builder())
    if shape.IsNull():
        raise ValueError("Empty reference B-rep.")
    return shape


def native_bytes(shape):
    from OCP.BRepTools import BRepTools

    output = io.BytesIO()
    BRepTools.Write_s(shape, output)
    return output.getvalue()


def step_shape(path):
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError("Invalid STEP reference.")
    return reader.OneShape()


def signed_solid(blob):
    return {
        "solid_brep": {
            "sha256": sha256(blob).hexdigest(),
            "base64": base64.b64encode(blob).decode("ascii"),
        }
    }


def solid_equal(left, right):
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.Precision import Precision
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.ShapeFix import ShapeFix_ShapeTolerance

    def numerical_copy(s):
        detached = BRepBuilderAPI_Copy(s, False, False).Shape()
        ShapeFix_ShapeTolerance().SetTolerance(detached, Precision.Confusion_s())
        return detached

    a, b = cq.Shape.cast(left), cq.Shape.cast(right)
    if (
        not a.Solids()
        or len(a.Solids()) != len(b.Solids())
        or not a.isValid()
        or not b.isValid()
    ):
        return False
    dense_left, dense_right = numerical_copy(left), numerical_copy(right)
    if native_bytes(dense_left) == native_bytes(dense_right):
        return True
    if (a.Center() - b.Center()).Length > REFERENCE_LENGTH_MM:
        return False
    if cq.Shape.cast(dense_left).isValid() and cq.Shape.cast(dense_right).isValid():
        left, right = dense_left, dense_right
    tolerance = (a.Area() + b.Area()) * Precision.Confusion_s()
    residual = 0.0
    for x, y in ((left, right), (right, left)):
        cut = BRepAlgoAPI_Cut(x, y)
        if (
            not cut.IsDone()
            or cut.Shape().IsNull()
            or not cq.Shape.cast(cut.Shape()).isValid()
        ):
            return False
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(cut.Shape(), props)
        residual += abs(props.Mass())
    return isfinite(residual) and residual <= tolerance


def matches(shape, reference):
    import cadquery as cq
    from OCP.Precision import Precision

    if not reference or shape is None:
        return False
    actual = cq.Shape.cast(shape)
    if actual.ShapeType() == "Vertex" and set(reference) in (
        {"vertex_mm"},
        {"vertex_m"},
    ):
        field = next(iter(reference))
        factor = 1000 if field == "vertex_m" else 1
        return (
            actual.Center() - cq.Vector(*[v * factor for v in reference[field]])
        ).Length <= Precision.Confusion_s()
    if set(reference) == {"solid_brep"}:
        source = reference["solid_brep"]
        blob = base64.b64decode(source["base64"], validate=True)
        return sha256(blob).hexdigest() == source["sha256"] and solid_equal(
            shape, native_shape(blob)
        )
    return False


def equivalent(left, right):
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.Precision import Precision
    from OCP.ShapeFix import ShapeFix_ShapeTolerance

    a, b = cq.Shape.cast(left), cq.Shape.cast(right)
    if a.Solids() or b.Solids():
        return solid_equal(left, right)
    if not a.isValid() or not b.isValid() or a.ShapeType() != b.ShapeType():
        return False
    if a.ShapeType() == "Vertex":
        return (a.Center() - b.Center()).Length <= Precision.Confusion_s()

    def normalized(shape):
        detached = BRepBuilderAPI_Copy(shape, False, False).Shape()
        ShapeFix_ShapeTolerance().SetTolerance(detached, Precision.Confusion_s())
        return native_bytes(detached)

    return normalized(left) == normalized(right)
