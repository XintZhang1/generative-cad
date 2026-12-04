"""Check an operator-specified through bore against the connected OCCT wall."""

from math import hypot, radians, tan
import cadquery as cq
from OCP.Precision import Precision
from OCP.gp import gp_Dir

from assembly_constraints import InterfaceError, opening
from mount_dimensions import length_mm
from local_topology import GEOMETRIC_MM, MM_PER_M
from relation_runtime import opposite_opening


def axial_stations(state, stations):
    """Measure the inner circular rims at all requested planar stations in one pass."""
    from symbolic import NeedValues

    body = state.execution.construction_shape if state.execution else None
    shape = cq.Shape.cast(body) if body is not None else None
    solids = shape.Solids() if shape is not None else []
    shape = solids[0] if len(solids) == 1 else None
    planes = [
        (f.Center().z, f) for f in shape.Faces() if f.geomType() == "PLANE"
        and f.normalAt().toDir().IsParallel(gp_Dir(0, 0, 1), Precision.Angular_s())
    ] if shape is not None else []
    bounds = shape.BoundingBox() if shape is not None else None
    results = {}
    for check in stations:
        result = {"datum": check.datum, "diameter": check.diameter}
        if check.inset:
            result["inset"] = check.inset
        results[check.id] = result
        try:
            inset = length_mm(state.document, check.inset) if check.inset else 0.0
            expected = length_mm(state.document, check.diameter)
        except NeedValues as exc:
            result.update(code="DRAWING_NEEDS_BINDING", symbols=exc.names)
            continue
        if inset < 0 or expected <= 0:
            result.update(code="DRAWING_DIMENSION_RANGE")
            continue
        if not bounds:
            result.update(code="NO_SINGLE_SOLID")
            continue
        station = bounds.zmax - inset if check.datum == "top" else bounds.zmin + inset
        faces = [face for z, face in planes if abs(z - station) <= GEOMETRIC_MM]
        found = []
        for face in faces:
            for rim in face.innerWires():
                try:
                    port = opening(rim)
                except InterfaceError:
                    continue
                if hypot(*port.center[:2]) <= GEOMETRIC_MM and all(abs(x) <= GEOMETRIC_MM for x in port.spine):
                    found.append(float(2 * port.radius))
        matched = any(abs(d - expected) <= GEOMETRIC_MM for d in found)
        code = "OK" if matched else ("OPENING_DIAMETER" if found else "NO_AXIAL_RIM" if faces else "NO_STATION_FACE")
        result.update(code=code, observed_diameters_m=sorted(d / MM_PER_M for d in found),
                      diameter_vs_symbol=sorted({"equal" if abs(d-expected) <= GEOMETRIC_MM
                                                 else "larger" if d > expected else "smaller" for d in found}),
                      rim_radius_equals_requested_diameter=any(abs(d/2-expected) <= GEOMETRIC_MM for d in found))
    return results


def mount_opening_width(state, width):
    from assembly_constraints import selected_pair
    from symbolic import NeedValues

    mount = state.document["mount"]
    try:
        expected = length_mm(state.document, width)
    except NeedValues as exc:
        return {"code": "DRAWING_NEEDS_BINDING", "symbols": exc.names}
    if not state.execution or state.execution.construction_shape is None:
        return {"code": "NO_SINGLE_SOLID"}
    body = cq.Shape.cast(state.execution.construction_shape)
    if len(body.Solids()) != 1:
        return {"code": "NO_SINGLE_SOLID"}
    try:
        seat = selected_pair(body, mount["part_face"], mount["part_axis"], moving=True)
    except InterfaceError as exc:
        return {"code": "MOUNT_OPENINGS_UNAVAILABLE", "detail": str(exc)}
    measured = [2*p.radius for p in seat.ports]
    return {"code": "OK" if all(abs(v-expected) <= GEOMETRIC_MM for v in measured) else "MOUNT_OPENING_WIDTH",
            "required_opening_width": width, "observed_widths_m": [v/MM_PER_M for v in measured]}


def axial_profile(state, check):
    """Gauge a centred +Z opening against the whole declared stock, including buried material."""
    from cad_sequence import geometry
    from quality_oracle import solid_equal
    from symbolic import NeedValues, value

    try:
        pilot = length_mm(state.document, check.pilot) / 2
        mouth = length_mm(state.document, check.entry) / 2
        if check.depth:
            depth = length_mm(state.document, check.depth)
        else:
            angle = value(state.document, check.included)
            if not 0 < angle < 180:
                return {"code": "DRAWING_DIMENSION_RANGE"}
            depth = (mouth-pilot) / tan(radians(angle / 2))
    except NeedValues as exc:
        return {"code": "DRAWING_NEEDS_BINDING", "symbols": exc.names}
    if not state.execution or state.execution.construction_shape is None:
        return {"code": "NO_SINGLE_SOLID"}
    wrapped, _ = geometry(state.execution.objects[check.stock])
    if wrapped is None:
        return {"code": "NO_STOCK_SOLID"}
    stock = cq.Shape.cast(wrapped)
    if len(stock.Solids()) != 1:
        return {"code": "NO_STOCK_SOLID"}
    bounds = stock.BoundingBox()
    if not 0 < pilot < mouth or not 0 < depth < bounds.zlen:
        return {"code": "DRAWING_DIMENSION_RANGE"}
    through = cq.Solid.makeCylinder(pilot, bounds.zlen, cq.Vector(0, 0, bounds.zmin))
    start = cq.Vector(0, 0, bounds.zmax-depth)
    recess = (cq.Solid.makeCylinder(mouth, depth, start) if check.depth else
              cq.Solid.makeCone(pilot, mouth, depth, start))
    target = stock.cut(through).cut(recess)
    matches = solid_equal(state.execution.construction_shape, target.wrapped)
    return {"code": "OK" if matches else "AXIAL_PROFILE_MISMATCH", "stock": check.stock}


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
    except (ValueError, TypeError) as exc:
        return {**info, "status": "unresolved", "detail": str(exc)}
