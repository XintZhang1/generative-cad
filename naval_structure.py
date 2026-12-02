"""World-space ship-ir structural operations on native hull intersections.

Lengths and block_x limits in the API are metres. Wires, returned B-reps and
DXF modelspace use millimetres. A station lies at the web mid-plane. Port is +Y.
"""

from math import isfinite
from pathlib import Path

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


def rectangle(points):
    return cq.Face.makeFromWires(cq.Wire.makePolygon(points, close=True))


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


def offset_face(face, distance, *, inward):
    """Resolve OCCT wire winding by measuring the resulting planar region."""
    area = face.Area()
    for sign in (-1.0, 1.0) if inward else (1.0, -1.0):
        try:
            wires = face.outerWire().offset2D(sign * distance, kind="intersection")
            if len(wires) != 1 or not wires[0].IsClosed():
                continue
            other = cq.Face.makeFromWires(wires[0])
            if (
                other.isValid()
                and 0 < other.Area()
                and (other.Area() < area if inward else other.Area() > area)
            ):
                return other
        except (ValueError, RuntimeError):
            continue
    # Patched IGES contours can contain sub-width reverse turns. OCCT rejects
    # their raw parallel curves. Compute the planar signed-distance region of
    # the same ordered contour; the source contact (outer) edge stays native.
    from OCP.BRepTools import BRepTools_WireExplorer
    from shapely.geometry import LineString, Polygon

    explorer = BRepTools_WireExplorer(face.outerWire().wrapped)
    vertices = []
    while explorer.More():
        edge = cq.Edge(explorer.Current())
        start = cq.Vertex(explorer.CurrentVertex()).Center()
        points, _ = edge.sample(TOPOLOGICAL_MM / 2)
        if (points[-1] - start).Length < (points[0] - start).Length:
            points.reverse()
        vertices.extend((p.y, p.z) for p in points[:-1])
        explorer.Next()
    surface = Polygon(vertices)
    if not surface.is_valid:
        raise ValueError("Invalid planar boundary in the source station.")
    inset = surface.buffer(-distance if inward else distance, join_style="mitre")
    if inset.geom_type != "Polygon" or inset.is_empty or inset.interiors:
        raise ValueError(
            "The specified width splits or collapses the planar frame contour."
        )
    inset = inset.simplify(TOPOLOGICAL_MM / 2, preserve_topology=True)
    x = face.Center().x
    contour = np.asarray(inset.exterior.coords)[:-1]
    segments = np.roll(contour, -1, axis=0) - contour
    tangents = segments / np.linalg.norm(segments, axis=1)[:, None]
    turns = np.einsum("ij,ij->i", tangents, np.roll(tangents, 1, axis=0))
    corners = list(np.flatnonzero(turns < np.cos(np.deg2rad(5)))) or [0]
    edges = []

    def fit(points):
        vectors = [cq.Vector(x, y, z) for y, z in points]
        if len(points) == 2:
            edges.append(cq.Edge.makeLine(*vectors))
            return
        segment = LineString(points)
        if (
            segment.hausdorff_distance(LineString([points[0], points[-1]]))
            <= TOPOLOGICAL_MM / 2
        ):
            edges.append(cq.Edge.makeLine(vectors[0], vectors[-1]))
            return
        try:
            spline = cq.Edge.makeSpline(vectors)
            samples, _ = spline.sample(TOPOLOGICAL_MM / 3)
            measured = LineString([(p.y, p.z) for p in samples])
            if measured.hausdorff_distance(segment) <= TOPOLOGICAL_MM:
                edges.append(spline)
                return
        except (ValueError, RuntimeError):
            pass
        mid = len(points) // 2
        fit(points[: mid + 1])
        fit(points[mid:])

    length = len(contour)
    for begin, end in zip(corners, corners[1:] + [corners[0] + length]):
        for start in range(begin, end, 32):
            fit(contour[np.arange(start, min(start + 32, end) + 1) % length])
    wire = cq.Wire.assembleEdges(edges)
    return single_face(cq.Face.makeFromWires(wire), "Offset frame contour")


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


def frame_parts_from_section(
    section,
    width_m,
    thickness_m,
    *,
    penetrations=(),
    lightening=(),
    flange_width_m=None,
    flange_thickness_m=None,
    block_x=None,
):
    """Build a transverse ring web and welded return on its inner contour.

    A pipe gallery crossing inside the open bay raises the transverse floor
    to give each specified pipe a full, material-backed clearance opening.
    """
    outer = profile(section, 0)
    width, t = positive(width_m, "frame width"), positive(thickness_m, "web thickness")
    fx = (
        min(width / 3, 8 * t)
        if flange_width_m is None
        else positive(flange_width_m, "return width")
    )
    ft = (
        min(width / 4, t)
        if flange_thickness_m is None
        else positive(flange_thickness_m, "return thickness")
    )
    if fx <= t or ft >= width:
        raise ValueError(
            "Return width must exceed web thickness; return thickness must fit within the web."
        )
    x = outer.Center().x
    holes = penetrations_at(x, penetrations)
    inside = offset_face(outer, width, inward=True)
    if holes:
        # Keep a material land beyond the bore and the inner return's footprint.
        z = max(c[2] + d / 2 + max(2 * t, ft) for c, d in holes)
        b = inside.BoundingBox()
        if z >= b.zmax:
            raise ValueError("No inner frame opening remains above these penetrations.")
        if z > b.zmin:
            low, high, top = b.ymin - width, b.ymax + width, b.zmax + width
            window = rectangle(
                [(x, low, z), (x, high, z), (x, high, top), (x, low, top)]
            )
            inside = single_face(inside.intersect(window), "Frame access opening")
    web = bore_profile(
        single_face(outer.cut(inside), "Frame web"),
        holes + penetrations_at(x, lightening),
    )
    lo, hi = axial_range(x, t, block_x)
    plate = prism(web, (hi - lo, 0, 0), (lo - x, 0, 0))
    expanded = offset_face(inside, ft, inward=False)
    lip = single_face(expanded.cut(inside), "Inner return")
    lo, hi = axial_range(x, fx, block_x)
    return {
        "original_web": plate,
        "web_profile": web,
        "return_profile": lip,
        "inside": inside,
        "expanded": expanded,
        "return_solid": prism(lip, (hi - lo, 0, 0), (lo - x, 0, 0)),
        "station_mm": x,
        "gauge_mm": t,
        "return_width_mm": hi - lo,
        "return_thickness_mm": ft,
    }


def frame_from_section(
    section,
    width_m,
    thickness_m,
    *,
    penetrations=(),
    lightening=(),
    flange_width_m=None,
    flange_thickness_m=None,
    block_x=None,
):
    parts = frame_parts_from_section(
        section,
        width_m,
        thickness_m,
        penetrations=penetrations,
        lightening=lightening,
        flange_width_m=flange_width_m,
        flange_thickness_m=flange_thickness_m,
        block_x=block_x,
    )
    return valid_solid(
        parts["original_web"].fuse(parts["return_solid"]).clean(), "Frame"
    )


def bulkhead_from_section(section, thickness_m, *, penetrations=(), block_x=None):
    """Build a full-depth transverse bulkhead; the optional bores are explicit openings."""
    face = profile(section, 0)
    x = face.Center().x
    face = bore_profile(face, penetrations_at(x, penetrations))
    lo, hi = axial_range(x, positive(thickness_m, "bulkhead thickness"), block_x)
    return valid_solid(prism(face, (hi - lo, 0, 0), (lo - x, 0, 0)), "Bulkhead")


def local_waterplane(waterline, block_x, side=None):
    face = profile(waterline, 2)
    x0, x1 = x_limits(block_x)
    b = face.BoundingBox()
    margin = max(b.ylen, TOPOLOGICAL_MM)
    y0, y1 = b.ymin - margin, b.ymax + margin
    if side == "port":
        y0 = 0.0
    elif side == "starboard":
        y1 = 0.0
    elif side is not None:
        raise ValueError("Choose port or starboard.")
    z = face.Center().z
    window = rectangle([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    return single_face(face.intersect(window), "Block waterplane")


def deck_from_waterline(waterline, thickness_m, block_x):
    """Clip the planar contour before extrusion. The specified level is the top of plate."""
    t = positive(thickness_m, "deck thickness")
    return valid_solid(
        prism(local_waterplane(waterline, block_x), (0, 0, -t)), "Local deck"
    )


def deck_panels_from_waterline(waterline, thickness_m, block_x, *, frame_shapes=()):
    """Split/notch the local deck against actual intersecting, higher-priority framing."""
    plate = deck_from_waterline(waterline, thickness_m, block_x)
    if frame_shapes:
        plate = plate.cut(*frame_shapes)
    panels = sorted(plate.Solids(), key=lambda s: (s.Center().x, s.Center().y))
    if not panels or any(not s.isValid() or s.Volume() <= 0 for s in panels):
        raise ValueError("Framing clearance leaves no valid deck panels.")
    return panels


def longitudinal_on_shell(
    hull, side, z_m, start_x_m, end_x_m, width_m, thickness_m, block_x
):
    """Shell-following shelf stringer cut from the side's actual waterline contour."""
    lo, hi = x_limits((start_x_m, end_x_m))
    left, right = x_limits(block_x)
    if lo < left - TOPOLOGICAL_MM or hi > right + TOPOLOGICAL_MM:
        raise ValueError("Requested longitudinal extends beyond this block.")
    w, t = (
        positive(width_m, "stringer width"),
        positive(thickness_m, "stringer thickness"),
    )
    level = local_waterplane(
        hull.waterline_at(z_m),
        (max(lo, left) / MM_PER_M, min(hi, right) / MM_PER_M),
        side,
    )
    if w >= level.BoundingBox().ylen:
        raise ValueError("Stringer width reaches past the ship centreline.")
    inward = -w if side == "port" else w
    strip = single_face(
        level.cut(level.translate((0, inward, 0))), "Waterline stringer"
    )
    return valid_solid(prism(strip, (0, 0, -t)), "Longitudinal")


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


def export_plate_dxf(shape, path, plane="YZ", *, station_m=None):
    """Export actual mid-plane cut loops, including bores, in local drawing millimetres."""
    b = shape.BoundingBox()
    if plane == "YZ":
        pos = (b.xmin + b.xmax) / 2 if station_m is None else station_m * MM_PER_M
        frame = cq.Plane((pos, 0, 0), (0, 1, 0), (1, 0, 0))
    elif plane == "XY":
        pos = (b.zmin + b.zmax) / 2 if station_m is None else station_m * MM_PER_M
        frame = cq.Plane((0, 0, pos), (1, 0, 0), (0, 0, 1))
    else:
        raise ValueError("Choose YZ or XY for the plate drawing.")
    section = cq.Workplane(frame).newObject([shape]).section()
    if not section.edges().vals():
        raise ValueError("The requested plate has no edges on that cutting plane.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.exportDXF(section, str(path))
    return path


def shell_section_template(hull, x_m, path):
    """Export a transverse mould/template curve at a station, without flattening the shell."""
    wire = hull.section_at(x_m)
    profile(wire, 0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = cq.Plane((x_m * MM_PER_M, 0, 0), (0, 1, 0), (1, 0, 0))
    cq.exporters.exportDXF(cq.Workplane(frame).newObject([wire]), str(path))
    return path


def shell_patch(hull, block_x, *, side=None, z_range_m=None):
    """Extract original curved shell faces in a block. No planar capping faces are added."""
    raw = hull.shape
    shape = raw if isinstance(raw, cq.Shape) else cq.Shape.cast(raw)
    x0, x1 = x_limits(block_x)
    b = shape.BoundingBox()
    pad = TOPOLOGICAL_MM
    y0, y1 = b.ymin - pad, b.ymax + pad
    if side == "port":
        y0 = 0
    elif side == "starboard":
        y1 = 0
    elif side is not None:
        raise ValueError("Choose port or starboard.")
    z0, z1 = (b.zmin - pad, b.zmax + pad) if z_range_m is None else x_limits(z_range_m)
    slab = cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, (x0, y0, z0))
    patches = [
        piece for face in shape.Faces() for piece in face.intersect(slab).Faces()
    ]
    if not patches:
        raise ValueError("No source shell surface in this block.")
    return cq.Compound.makeCompound(patches)
