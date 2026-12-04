"""Native equivalence witness for topology regression checks."""


import io
from math import isfinite


REFERENCE_LENGTH_MM = 1e-8 * 1000


def native_bytes(shape):
    from OCP.BRepTools import BRepTools

    output = io.BytesIO()
    BRepTools.Write_s(shape, output)
    return output.getvalue()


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
