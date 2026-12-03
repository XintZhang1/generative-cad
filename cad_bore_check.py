"""Check an operator-specified through bore against the connected OCCT wall."""

from math import hypot
import cadquery as cq
from OCP.Precision import Precision
from OCP.gp import gp_Dir

from assembly_constraints import InterfaceError, opening
from assembly_recommend import length_mm
from local_topology import GEOMETRIC_MM
from relation_runtime import opposite_opening


def through_bore(state, spec):
    if spec is None:
        return {"status": "not_configured"}
    if not isinstance(spec, dict) or set(spec) - {
        "diameter",
        "entry_face",
        "center_on_z_axis",
    }:
        return {"status": "invalid_requirement"}
    diameter = spec.get("diameter")
    face = spec.get("entry_face")
    central = spec.get("center_on_z_axis", False)
    if not isinstance(face, str) or type(central) is not bool:
        return {"status": "invalid_requirement"}
    info = {
        "source": "OCCT connected cylindrical wall",
        "diameter": diameter,
        "entry_face": face,
        "center_on_z_axis": central,
    }
    if state.execution is None or state.execution.construction_shape is None:
        return {**info, "status": "no_body"}
    try:
        expected = length_mm(state.document, diameter)
        body = cq.Shape.cast(state.execution.construction_shape)
        faces = cq.Workplane(obj=body).faces(face).vals()
        if len(faces) != 1 or faces[0].geomType() != "PLANE" or len(body.Solids()) != 1:
            return {**info, "status": "ambiguous_region"}
        if central and not faces[0].normalAt().toDir().IsParallel(
            gp_Dir(0, 0, 1), Precision.Angular_s()
        ):
            return {**info, "status": "requires_axial_entry"}
        candidates = []
        for rim in faces[0].innerWires():
            try:
                port = opening(rim)
            except InterfaceError:
                continue
            if any(abs(x) > GEOMETRIC_MM for x in port.spine):
                continue
            if central and hypot(*port.center[:2]) > GEOMETRIC_MM:
                continue
            actual = 2 * port.radius
            relation = (
                "equal"
                if abs(expected - actual) <= GEOMETRIC_MM
                else "larger"
                if actual > expected
                else "smaller"
            )
            candidates.append(
                {
                    "diameter_vs_symbol": relation,
                    "connected_through": opposite_opening(body, faces[0], rim, port),
                }
            )
        passed = any(
            c["diameter_vs_symbol"] == "equal" and c["connected_through"]
            for c in candidates
        )
        return {
            **info,
            "status": "verified" if passed else "unmet",
            "openings": candidates,
        }
    except (ValueError, TypeError, RuntimeError) as exc:
        return {**info, "status": "unresolved", "detail": str(exc)}
