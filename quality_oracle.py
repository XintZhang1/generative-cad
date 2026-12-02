from cad_sequence import replay
from kernel import difference


def matches(shape, reference):
    import cadquery as cq
    from OCP.Precision import Precision

    if shape is None or not reference:
        return False
    actual = cq.Shape.cast(shape)
    if set(reference) == {"vertex_mm"} and actual.ShapeType() == "Vertex":
        center = actual.Center()
        return (
            center - cq.Vector(*reference["vertex_mm"])
        ).Length <= Precision.Confusion_s()
    if set(reference) == {"solid_history"} and actual.Solids():
        expected = replay(reference["solid_history"]).shape
        return (
            expected is not None
            and len(actual.Solids()) == len(cq.Shape.cast(expected).Solids())
            and difference(shape, expected)["equivalent"]
        )
    return False
