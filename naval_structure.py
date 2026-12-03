"""Build the bulkhead from its native section and cut a service passage."""


from math import isfinite
import cadquery as cq
import numpy as np
from local_topology import MM_PER_M, TOPOLOGICAL_MM


def positive(m, name):
    if not isfinite(m) or m <= 0:
        raise ValueError(f"{name} must be a positive finite length.")
    return m * MM_PER_M


def x_limits(block_x):
    low, high = block_x
    if not isfinite(low) or not isfinite(high) or low >= high:
        raise ValueError("Specify increasing finite block_x limits.")
    return low * MM_PER_M, high * MM_PER_M


def profile(wire, axis):
    if not isinstance(wire, cq.Wire) or not wire.IsClosed():
        raise ValueError("Expected a closed native intersection wire.")
    b = wire.BoundingBox()
    if (b.xlen, b.ylen, b.zlen)[axis] > TOPOLOGICAL_MM:
        raise ValueError("Intersection is not in the expected ship coordinate plane.")
    face = cq.Face.makeFromWires(wire)
    if not face.isValid() or face.Area() <= 0:
        raise ValueError("Invalid planar hull intersection.")
    return face


def single_face(shape, role):
    faces = shape.Faces()
    if len(faces) != 1 or not faces[0].isValid() or faces[0].Area() <= 0:
        raise ValueError(f"{role} must select one connected planar region.")
    return faces[0]


def valid_solid(shape, role):
    solids = shape.Solids()
    if len(solids) != 1 or not solids[0].isValid() or solids[0].Volume() <= 0:
        raise ValueError(f"{role} did not produce a single valid solid.")
    return solids[0]


def prism(face, vector, shift=(0, 0, 0)):
    return cq.Solid.extrudeLinear(
        face.outerWire(), face.innerWires(), vector
    ).translate(shift)


def axial_range(station, length, block_x):
    lo, hi = station - length / 2, station + length / 2
    if block_x is not None:
        left, right = x_limits(block_x)
        if not left - TOPOLOGICAL_MM <= station <= right + TOPOLOGICAL_MM:
            raise ValueError("Station lies outside the selected hull block.")
        lo, hi = max(lo, left), min(hi, right)
    if hi <= lo:
        raise ValueError("Section has no thickness in this block.")
    return lo, hi


def penetrations_at(section_x, holes):
    result = []
    for item in holes:
        center = np.asarray(item["center_m"], dtype=float) * MM_PER_M
        if (
            center.shape != (3,)
            or not np.isfinite(center).all()
            or abs(center[0] - section_x) > TOPOLOGICAL_MM
        ):
            raise ValueError(
                "Opening centre does not lie on the requested frame station."
            )
        diameter = positive(item["hole_diameter_m"], "hole diameter")
        result.append((center, diameter))
    return result


def bore_profile(face, openings):
    for center, diameter in openings:
        circle = cq.Wire.makeCircle(
            diameter / 2, cq.Vector(*center), cq.Vector(1, 0, 0)
        )
        disk = cq.Face.makeFromWires(circle)
        cut = single_face(face.cut(disk), "Web opening")
        if abs((face.Area() - cut.Area()) / disk.Area() - 1) > 1e-5 or len(
            cut.innerWires()
        ) <= len(face.innerWires()):
            raise ValueError(
                "Opening does not have a complete material rim inside the web."
            )
        face = cut
    return face


def bulkhead_from_section(section, thickness_m, *, penetrations=(), block_x=None):
    """Build a full-depth transverse bulkhead; the optional bores are explicit openings."""
    face = profile(section, 0)
    x = face.Center().x
    face = bore_profile(face, penetrations_at(x, penetrations))
    lo, hi = axial_range(x, positive(thickness_m, "bulkhead thickness"), block_x)
    return valid_solid(prism(face, (hi - lo, 0, 0), (lo - x, 0, 0)), "Bulkhead")


def cut_passage(host, center_m, direction, diameter_m):
    """Drill along the actual route axis through all material at the crossing."""
    p = np.asarray(center_m, dtype=float) * MM_PER_M
    v = np.asarray(direction, dtype=float)
    if (
        p.shape != (3,)
        or v.shape != (3,)
        or not np.isfinite([p, v]).all()
        or np.linalg.norm(v) == 0
    ):
        raise ValueError("A passage needs a finite centre and direction.")
    v = v / np.linalg.norm(v)
    b = host.BoundingBox()
    points = np.array(
        [
            (x, y, z)
            for x in (b.xmin, b.xmax)
            for y in (b.ymin, b.ymax)
            for z in (b.zmin, b.zmax)
        ]
    )
    projections = (points - p) @ v
    r = positive(diameter_m, "passage diameter") / 2
    a, c = projections.min() - TOPOLOGICAL_MM, projections.max() + TOPOLOGICAL_MM
    tool = cq.Solid.makeCylinder(r, c - a, cq.Vector(*(p + a * v)), cq.Vector(*v))
    result = valid_solid(host.cut(tool), "Passage")
    if host.Volume() - result.Volume() <= TOPOLOGICAL_MM**3:
        raise ValueError("Passage axis misses the host material.")
    return result
