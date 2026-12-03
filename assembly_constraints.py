"""Generate and verify mates for a planar seat with two ordered mounting ports."""

from dataclasses import dataclass
from math import pi

import cadquery as cq
import numpy as np
import slvs
from native_faults import component, BackendFault
from OCP.gp import gp_Trsf

from kernel import _sketch_lock
from local_topology import GEOMETRIC_MM as EPS, MM_PER_M, check_domain


class InterfaceError(ValueError):
    pass


def vec(point):
    return np.array(point.toTuple(), dtype=float)


def unit(v):
    if np.shape(v) != (3,):
        raise InterfaceError("A mounting direction must have three components")
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length <= np.finfo(float).eps:
        raise InterfaceError("Degenerate mounting direction")
    return v / length


@dataclass
class Port:
    center: np.ndarray
    radius: float
    spine: np.ndarray


def opening(wire):
    arcs, sides = {}, []
    for edge in wire.Edges():
        if edge.geomType() == "LINE":
            sides.append(edge.Length())
        elif edge.geomType() == "CIRCLE":
            center = vec(edge.arcCenter())
            key = next(
                (k for k in arcs if np.linalg.norm(np.array(k) - center) <= EPS),
                tuple(center),
            )
            arcs.setdefault(key, []).append((edge.radius(), edge.Length()))
        else:
            raise InterfaceError("Opening includes an unsupported boundary curve")
    if not arcs:
        raise InterfaceError("Opening has no cylindrical end")
    radius = next(iter(arcs.values()))[0][0]
    if any(abs(r - radius) > EPS for entries in arcs.values() for r, _ in entries):
        raise InterfaceError("Opening end radii differ")
    centers = [np.array(c) for c in arcs]
    lengths = [sum(length for _, length in entries) for entries in arcs.values()]
    if (
        len(centers) == 1
        and not sides
        and abs(lengths[0] - 2 * pi * radius) <= 2 * pi * EPS
    ):
        return Port(centers[0], radius, np.zeros(3))
    if len(centers) == 2:
        span = centers[1] - centers[0]
        if (
            len(sides) == 2
            and all(abs(s - np.linalg.norm(span)) <= EPS for s in sides)
            and all(abs(s - pi * radius) <= pi * EPS for s in lengths)
        ):
            return Port(sum(centers) / 2, radius, span)
    raise InterfaceError("Opening is neither a round bore nor a straight capsule")


@dataclass
class Pair:
    face: cq.Face
    ports: list
    axes: np.ndarray
    origin: np.ndarray
    pitch: float

    @property
    def slots(self):
        return np.linalg.norm(self.ports[0].spine) > EPS


def pair(face, direction, moving=False):
    if face.geomType() != "PLANE" or len(face.innerWires()) != 2:
        raise InterfaceError("A planar seat with exactly two openings is required")
    ports = [opening(w) for w in face.innerWires()]
    hint = unit(np.asarray(direction, dtype=float))
    ports.sort(key=lambda p: p.center @ hint)
    delta = ports[1].center - ports[0].center
    if delta @ hint <= EPS:
        raise InterfaceError("The datum does not distinguish the two openings")
    z = unit(vec(face.normalAt())) * (-1 if moving else 1)
    x = unit(delta - (delta @ z) * z)
    spans = [np.linalg.norm(p.spine) for p in ports]
    if (spans[0] > EPS) != (spans[1] > EPS) or any(
        np.linalg.norm(np.cross(p.spine, x)) > EPS for p in ports
    ):
        raise InterfaceError("Slots must be parallel to the mounting baseline")
    return Pair(
        face,
        ports,
        np.column_stack((x, np.cross(z, x), z)),
        (ports[0].center + ports[1].center) / 2,
        np.linalg.norm(delta),
    )


def selected_pair(body, selector, direction, moving=False):
    faces = cq.Workplane(obj=body).faces(selector).vals()
    if len(faces) != 1:
        raise InterfaceError("The mounting face selection must be unique")
    return pair(faces[0], direction, moving)


def planar_solve(fixed, part, offset=None):
    with component("constraints"), _sketch_lock:
        slvs.clear_sketch()
        plane = slvs.add_base_2d(1)
        anchors = [
            slvs.add_point_2d(1, sign * fixed.pitch / 2, 0, plane) for sign in (-1, 1)
        ]
        baseline = slvs.add_line_2d(1, *anchors, plane)
        pts = [
            slvs.add_point_2d(2, sign * part.pitch / 2, 0, plane) for sign in (-1, 1)
        ]
        slvs.distance(2, *pts, part.pitch, plane)
        slvs.coincident(2, pts[0], baseline if part.slots else anchors[0], plane)
        slvs.coincident(2, pts[1], baseline, plane)
        if offset is not None:
            x = offset - part.pitch / 2
            guide = slvs.add_line_2d(
                1,
                *[slvs.add_point_2d(1, x, y, plane) for y in (-part.pitch, part.pitch)],
                plane,
            )
            slvs.coincident(2, pts[0], guide, plane)
        status, failed = slvs.solve_sketch(2, True)
        if status["result"] != slvs.ResultFlag.OKAY or failed:
            raise InterfaceError("SolveSpace could not satisfy the proposed mates")
        solved = np.array(
            [[slvs.get_param_value(h) for h in point["param"][:2]] for point in pts]
        )
        if not np.isfinite(solved).all():
            raise BackendFault("constraints", "nonfinite_solution", "SolveSpace reported success with nonfinite pin coordinates.")
        if solved[1, 0] <= solved[0, 0] or np.max(abs(solved[:, 1])) > EPS:
            raise InterfaceError(
                "The solved pin correspondence is reversed or off the datum"
            )
        center = float(solved[:, 0].mean())
        if offset is not None and abs(center - offset) > EPS:
            raise InterfaceError(
                "The solved lock position differs from the requested one"
            )
        return int(status["dof"]), center


def location(rotation, shift):
    t = gp_Trsf()
    t.SetValues(*np.column_stack((rotation, shift)).ravel().tolist())
    return cq.Location(t)


def verify_slide(fixed_body, fixed, moving_body, part, rotation, pin, depth, lo, hi):
    axis, normal = fixed.axes[:, 0], fixed.axes[:, 2]
    center, span = (lo + hi) / 2, hi - lo
    pose = location(rotation, fixed.origin + center * axis - rotation @ part.origin)
    moved = moving_body.moved(pose)
    seat = part.face.moved(pose)
    local = location(fixed.axes.T, -fixed.axes.T @ fixed.origin)
    if (
        fixed_body.moved(local).BoundingBox().zmax > EPS
        or moved.moved(local).BoundingBox().zmin < -EPS
    ):
        raise InterfaceError(
            "Cannot certify separate solid half-spaces throughout travel"
        )
    for delta in (-span / 2, span / 2):
        check_domain(moved.translate(tuple(delta * axis)).wrapped)
    for port in fixed.ports:
        plane = cq.Plane(
            origin=tuple(port.center - depth * normal),
            xDir=tuple(axis),
            normal=tuple(normal),
        )
        swept = cq.Workplane(plane).slot2D(span + pin, pin).extrude(2 * depth).val()
        if swept.intersect(moved).Volume() > pi * (pin / 2) ** 2 * EPS:
            raise InterfaceError(
                "Solid material obstructs a pin within the slot travel"
            )
    # Translating a planar face by d can change overlapping area by at most perimeter * d.
    perimeter = sum(edge.Length() for edge in seat.Edges())
    for delta in (-span / 4, span / 4):
        area = seat.translate(tuple(delta * axis)).intersect(fixed.face).Area()
        if area <= perimeter * span / 4 + EPS**2:
            raise InterfaceError(
                "Cannot certify continuous seating contact throughout travel"
            )


def propose_mates(
    fixed_body, fixed, moving_body, part, pin_diameter, lock=None, lock_symbol=None
):
    if fixed.slots or not np.isfinite(pin_diameter) or pin_diameter <= 0:
        raise InterfaceError(
            "Two fixed pin axes and a positive pin diameter are required"
        )
    if any(2 * p.radius + EPS < pin_diameter for p in [*fixed.ports, *part.ports]):
        raise InterfaceError("A pin is larger than its opening")
    mismatch = fixed.pitch - part.pitch
    lo, hi = 0.0, 0.0
    mates = [
        {"op": "MatePlanes", "refs": ["part.seat", "frame.seat"], "sense": "opposed"}
    ]
    if part.slots:
        spans = [np.linalg.norm(p.spine) / 2 for p in part.ports]
        shifts = [-mismatch / 2, mismatch / 2]
        lo, hi = (
            max(x - s for x, s in zip(shifts, spans)),
            min(x + s for x, s in zip(shifts, spans)),
        )
        if hi - lo <= EPS:
            raise InterfaceError(
                "The two finite slot centerlines have no shared travel"
            )
        mates.extend(
            {"op": "PinOnSlotCenterline", "refs": ["frame.axis" + k, "part.slot" + k]}
            for k in ("A", "B")
        )
        mates.append(
            {
                "op": "LimitTravel",
                "refs": [
                    "part.slotA.ends",
                    "part.slotB.ends",
                    "frame.axisA",
                    "frame.axisB",
                ],
            }
        )
    else:
        if abs(mismatch) > EPS:
            raise InterfaceError("The two bore pitches do not match")
        mates.extend(
            [
                {"op": "Coaxial", "refs": ["part.boreA", "frame.axisA"]},
                {
                    "op": "AlignBaseline",
                    "refs": ["part.A_to_B", "frame.A_to_B"],
                    "sense": "same",
                },
            ]
        )
    if lock is not None:
        if (
            not part.slots
            or not np.isfinite(lock)
            or lock < lo - EPS
            or lock > hi + EPS
        ):
            raise InterfaceError(
                "The requested lock position is outside available slot travel"
            )
        if not isinstance(lock_symbol, str) or not lock_symbol.startswith(("$", "-$")):
            raise InterfaceError(
                "A locking mate must retain the operator's position symbol"
            )
        mates.append(
            {
                "op": "LockAlongDatum",
                "refs": ["part.midpoint", "frame.midpoint"],
                "value": lock_symbol,
            }
        )
    dof, natural_center = planar_solve(fixed, part, lock)
    if dof != int(part.slots and lock is None):
        raise InterfaceError("The proposed mates give unexpected mobility")
    rotation = fixed.axes @ part.axes.T
    normal = fixed.axes[:, 2]
    poses = (
        [lock]
        if lock is not None
        else [lo, (lo + hi) / 2, hi]
        if part.slots
        else [natural_center]
    )
    depth = (
        moving_body.BoundingBox().DiagonalLength
        + fixed_body.BoundingBox().DiagonalLength
    )
    if part.slots:
        verify_slide(
            fixed_body, fixed, moving_body, part, rotation, pin_diameter, depth, lo, hi
        )
    pins = [
        cq.Solid.makeCylinder(
            pin_diameter / 2, 2 * depth, tuple(p.center - depth * normal), tuple(normal)
        )
        for p in fixed.ports
    ]
    pin_volume_tolerance = pi * (pin_diameter / 2) ** 2 * EPS
    if any(pin.intersect(fixed_body).Volume() > pin_volume_tolerance for pin in pins):
        raise InterfaceError("Solid material obstructs a mounting pin")
    samples = []
    for offset in poses:
        if part.slots:
            driven_dof, offset = planar_solve(fixed, part, offset)
            if driven_dof:
                raise InterfaceError("The sampled pose is not fully located")
        translation = fixed.origin + offset * fixed.axes[:, 0] - rotation @ part.origin
        pose = location(rotation, translation)
        moved = moving_body.moved(pose)
        check_domain(moved.wrapped)
        seat = part.face.moved(pose)
        if np.linalg.norm(vec(seat.normalAt()) + normal) * part.pitch > EPS:
            raise InterfaceError("Seat normals do not oppose after solving")
        if (
            abs((vec(seat.Center()) - fixed.origin) @ normal) > EPS
            or seat.intersect(fixed.face).Area() <= EPS**2
        ):
            raise InterfaceError("The two seating faces have no contact patch")
        if any(
            s.Volume() > s.Area() * EPS for s in fixed_body.intersect(moved).Solids()
        ):
            raise InterfaceError("The mounted bodies overlap")
        # Check pin passage in the actual solids, including material behind the selected seat.
        if any(pin.intersect(moved).Volume() > pin_volume_tolerance for pin in pins):
            raise InterfaceError("Solid material obstructs a mounting pin")
        if not part.slots and any(
            np.linalg.norm(rotation @ a.center + translation - b.center) > EPS
            for a, b in zip(part.ports, fixed.ports)
        ):
            raise InterfaceError(
                "Second bore misses its corresponding pin after solving"
            )
        samples.append((offset, pose, translation))
    offset, pose, translation = samples[len(samples) // 2]
    report = {
        "constraints": mates,
        "pose_dof": dof,
        "profile": "slots" if part.slots else "bores",
        "travel_interval_m": [lo / MM_PER_M, hi / MM_PER_M],
        "verified_offsets_m": [x / MM_PER_M for x, _, _ in samples],
        "clearance_check": "swept_pin_volumes_and_separating_plane"
        if part.slots
        else "static_solid_intersections",
        "pose_in_frame": {
            "rotation": rotation.tolist(),
            "translation_m": (translation / MM_PER_M).tolist(),
        },
        "seat_in_frame": {
            "axes": fixed.axes.tolist(),
            "center_m": (fixed.origin / MM_PER_M).tolist(),
        },
        "reference": "Frame fixed. SolveSpace evaluates the in-plane rigid pose after the opposed planar mate.",
    }
    return report, moving_body.moved(pose)
