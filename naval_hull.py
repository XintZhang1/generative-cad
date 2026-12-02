"""Import the SIMMAN KCS hull and intersect its native spline faces in millimetres."""

from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
import tempfile
from zipfile import ZipFile

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader


SOURCE_URL = "https://simman2020.kr/download/KCS-Hull.zip"
SOURCE_PAGE = "https://simman2020.kr/contents/KCS.php"
SVA_SHA256 = "6f5556b2b5e58e14e721eaf438fc2f7874e051c1a858d77d7aa837af17db917d"
LPP_M = 230.0
MM = 1000.0
EDGE_TOL_MM = 1e-5
# The original, unsewn IGES contains separate fitted patches. Larger discontinuities
# are never joined as if they were seams. All actual trim/bridge distances are reported.
PATCH_LIMIT_MM = 0.001 * LPP_M * MM
SUFFIXES = {".igs", ".iges", ".stp", ".step"}


def _bounds(shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
    return box.Get()


def _read_native(path):
    reader = (
        IGESControl_Reader()
        if path.suffix.lower() in {".igs", ".iges"}
        else STEPControl_Reader()
    )
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() == 0:
        raise ValueError("OCCT could not import the source hull.")
    return cq.Shape.cast(reader.OneShape())


def _intersect(shape, kind, coord):
    normal, origin = (
        ((1, 0, 0), (coord, 0, 0)) if kind == "station" else ((0, 0, 1), (0, 0, coord))
    )
    plane = gp_Pln(gp_Pnt(*origin), gp_Dir(*normal))
    section = BRepAlgoAPI_Section(shape.wrapped, plane, False)
    section.Approximation(True)
    section.Build()
    if not section.IsDone() or section.Shape().IsNull():
        raise ValueError(
            f"OCCT failed to intersect the hull at {kind} {coord / MM:g} m."
        )
    distinct = []
    for edge in cq.Shape.cast(section.Shape()).Edges():
        if edge.Length() <= EDGE_TOL_MM:
            continue
        a, b, middle = edge.startPoint(), edge.endPoint(), edge.positionAt(0.5)
        if any(
            (middle - m).Length < 0.01
            and (
                max((a - u).Length, (b - v).Length) < 0.01
                or max((a - v).Length, (b - u).Length) < 0.01
            )
            for _, u, v, m in distinct
        ):
            continue
        distinct.append((edge, a, b, middle))
    if not distinct:
        raise ValueError(f"No shell edges intersect the requested {kind}.")
    return [(e, a, b) for e, a, b, _ in distinct]


def _order_half(edges, kind):
    ends = [
        (i, j, p) for i, (_, a, b) in enumerate(edges) for j, p in enumerate((a, b))
    ]
    centre_ends = [row for row in ends if abs(row[2].y) < 0.5]
    candidates = centre_ends or ends
    if kind == "station":
        first, side, _ = min(candidates, key=lambda row: (row[2].z, abs(row[2].y)))
    else:
        first, side, _ = min(candidates, key=lambda row: (row[2].x, abs(row[2].y)))
    remaining = dict(enumerate(edges))
    edge, a, b = remaining.pop(first)
    chain = [[edge, b, a] if side else [edge, a, b]]
    while remaining:
        end = chain[-1][2]
        distance, index, side = min(
            ((p - end).Length, i, j)
            for i, (_, a, b) in remaining.items()
            for j, p in enumerate((a, b))
        )
        if distance > PATCH_LIMIT_MM:
            raise ValueError(
                f"Disjoint {kind} contours; next native curve lies {distance / MM:g} m away."
            )
        edge, a, b = remaining.pop(index)
        chain.append([edge, b, a] if side else [edge, a, b])
    return chain


def _join_half(edges, kind):
    chain = _order_half(edges, kind)
    trims = []
    for left, right in zip(chain, chain[1:]):
        old_left, old_right = left[2], right[1]
        gap = (old_left - old_right).Length
        if gap <= EDGE_TOL_MM:
            continue
        near = BRepExtrema_DistShapeShape(left[0].wrapped, right[0].wrapped)
        if not near.IsDone() or near.Value() >= gap - EDGE_TOL_MM:
            continue
        candidates = []
        for i in range(1, near.NbSolution() + 1):
            a, b = cq.Vector(near.PointOnShape1(i)), cq.Vector(near.PointOnShape2(i))
            da, db = (old_left - a).Length, (old_right - b).Length
            if max(da, db) <= PATCH_LIMIT_MM:
                candidates.append((da + db, a, b))
        if candidates:
            amount, left[2], right[1] = min(candidates, key=lambda item: item[0])
            if amount > EDGE_TOL_MM:
                trims.append(amount / MM)
    joined, bridges = [], []
    last, first = None, None
    for edge, a, b in chain:
        if (a - b).Length <= EDGE_TOL_MM:
            continue
        ends = [edge.startPoint(), edge.endPoint()]
        if not all(min((p - e).Length for e in ends) <= EDGE_TOL_MM for p in (a, b)):
            ua, ub = edge.paramAt(a), edge.paramAt(b)
            edge = edge.trim(min(ua, ub), max(ua, ub))
        s, t = edge.startPoint(), edge.endPoint()
        if (s - a).Length > (t - a).Length:
            s, t = t, s
        if first is None:
            first = s
        if last is not None and (last - s).Length > EDGE_TOL_MM:
            gap = (last - s).Length
            if gap > PATCH_LIMIT_MM:
                raise ValueError(
                    "Native source patches do not meet within the seam allowance."
                )
            joined.append(cq.Edge.makeLine(last, s))
            bridges.append(gap / MM)
        joined.append(edge)
        last = t
    if first is None:
        raise ValueError("No usable native section curves.")
    return joined, first, last, trims, bridges


class Hull:
    """Public coordinates are metres. The hull Shape and returned wires use OCCT mm."""

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        original = path.read_bytes()
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                choices = [
                    info
                    for info in archive.infolist()
                    if Path(info.filename).suffix.lower() in SUFFIXES
                ]
                if len(choices) != 1:
                    raise ValueError(
                        "Select an archive containing exactly one native ship surface file."
                    )
                member = choices[0].filename
                data = archive.read(choices[0])
        elif path.suffix.lower() in SUFFIXES:
            member, data = path.name, original
        else:
            raise ValueError("Use a KCS IGES, STEP, or the official hull ZIP.")
        native_sha = sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp) / ("ship" + Path(member).suffix.lower())
            native.write_bytes(data)
            sample = _read_native(native)
        xmin, ymin, zmin, xmax, ymax, zmax = _bounds(sample)
        # SVA writes full-scale metre coordinates; OCCT's IGES reader converts them to mm.
        # Distinguish a metre-target OCCT installation from the usual mm-target import.
        scale = min((1.0, MM), key=lambda f: abs((xmax - xmin) * f - 243844.162))
        if not (
            abs(xmin * scale + 6000) < 30
            and abs(xmax * scale - 237844.162) < 30
            and abs(max(abs(ymin), abs(ymax)) * scale - 16122.78) < 70
            and abs(zmax * scale - 23500) < 30
            and abs(zmin * scale) < 30
        ):
            raise ValueError(
                "The imported extents do not match the verified full-scale SIMMAN/SVA KCS frame."
            )
        if scale != 1:
            sample = sample.scale(scale)
        source_faces = sample.Faces()
        if ymin * scale < -1000 and ymax * scale > 1000:
            positive = [
                f for f in source_faces if _bounds(f)[1] >= -1 and f.Center().y > 0
            ]
            if len(positive) * 2 != len(source_faces):
                raise ValueError(
                    "A full source must separate its port/starboard surface patches."
                )
            half = cq.Compound.makeCompound(positive)
            full = sample
            mirrored = False
        else:
            half = sample if ymax >= abs(ymin) else sample.mirror("XZ")
            full = cq.Compound.makeCompound([half, half.mirror("XZ")])
            mirrored = True
        instance = cls()
        instance._half = half
        instance.shape = full
        instance.geom_type_counts = dict(Counter(f.geomType() for f in full.Faces()))
        bounds = tuple(n / MM for n in _bounds(full))
        instance.bounds = dict(
            zip(("xmin", "ymin", "zmin", "xmax", "ymax", "zmax"), bounds)
        )
        instance.bounds_m = bounds
        instance.metadata = {
            "source": str(path),
            "member": member,
            "archive_or_file_sha256": sha256(original).hexdigest(),
            "native_sha256": native_sha,
            "official_sva_bytes_verified": native_sha == SVA_SHA256,
            "source_url": SOURCE_URL,
            "source_page": SOURCE_PAGE,
            "lpp_m": LPP_M,
            "source_frame": "SVA KCS, X forward from aft perpendicular, +Y port, Z up from baseline",
            "public_length_unit": "m",
            "occt_length_unit": "mm",
            "source_to_full_scale": 1,
            "occt_import_to_mm": scale,
            "mirrored_in_xz": mirrored,
            "source_faces": len(source_faces),
            "face_types": instance.geom_type_counts,
            "bounds_m": instance.bounds,
        }
        instance.source_metadata = instance.metadata
        instance._cuts, instance.cut_evidence = {}, {}
        return instance

    def _cut(self, at_m, kind):
        if type(at_m) not in (float, int) or not isfinite(at_m):
            raise ValueError("A hull cut needs a finite coordinate in metres.")
        at_m = float(at_m)
        k = (kind, at_m)
        if k in self._cuts:
            return self._cuts[k]
        raw = _intersect(self._half, kind, at_m * MM)
        half, a, b, trims, bridges = _join_half(raw, kind)
        edges = [*half, *(e.mirror("XZ") for e in half)]
        closures = []
        for p in (a, b):
            other = cq.Vector(p.x, -p.y, p.z)
            distance = (p - other).Length
            if distance <= EDGE_TOL_MM:
                continue
            closure = (
                "centreplane seam"
                if distance < 1
                else (
                    "straight deck boundary across original sheer"
                    if kind == "station"
                    else "straight waterplane boundary across original open shell"
                )
            )
            edges.append(cq.Edge.makeLine(p, other))
            closures.append(
                {
                    "kind": closure,
                    "length_m": distance / MM,
                    "from_m": [v / MM for v in p.toTuple()],
                    "to_m": [v / MM for v in other.toTuple()],
                }
            )
        wire = cq.Wire.assembleEdges(edges)
        if not wire.IsClosed() or len(wire.Edges()) != len(edges) or not wire.isValid():
            raise ValueError(
                f"The {kind} contour at {at_m:g} m could not be assembled as one closed native wire."
            )
        face = cq.Face.makeFromWires(wire)
        if not face.isValid() or face.Area() <= 0:
            raise ValueError(
                f"The closed {kind} at {at_m:g} m does not bound a valid planar face."
            )
        self._cuts[k] = wire
        self.cut_evidence[f"{kind}:{at_m:g}"] = {
            "coordinate_m": at_m,
            "native_half_edges": len(raw),
            "full_edges": len(edges),
            "curve_types": dict(Counter(e.geomType() for e in edges)),
            "area_m2": face.Area() / MM**2,
            "half_patch_trims_m": trims,
            "half_patch_bridges_m": bridges,
            "closures": closures,
        }
        return wire

    def section_at(self, x_m):
        return self._cut(x_m, "station")

    def waterline_at(self, z_m):
        return self._cut(z_m, "waterline")

    def waterplane_in_block(self, z_m, block_x):
        """Closed local waterline in mm, using the real shell and both transverse block cuts."""
        aft, fore = map(float, block_x)
        z_m = float(z_m)
        if not all(map(isfinite, (aft, fore, z_m))) or aft >= fore:
            raise ValueError(
                "A local waterplane needs increasing, finite block limits."
            )
        key = ("block_waterline", z_m, aft, fore)
        if key in self._cuts:
            return self._cuts[key]
        x0, x1, z = aft * MM, fore * MM, z_m * MM
        bounds = _bounds(self._half)
        clip = cq.Solid.makeBox(
            x1 - x0, bounds[4] - bounds[1] + 2, 2, (x0, bounds[1] - 1, z - 1)
        )
        segments = []
        for edge, _, _ in _intersect(self._half, "waterline", z):
            box = edge.BoundingBox()
            if box.xmax < x0 or box.xmin > x1:
                continue
            for cut in edge.intersect(clip).Edges():
                if cut.Length() > EDGE_TOL_MM:
                    segments.append((cut, cut.startPoint(), cut.endPoint()))
        if not segments:
            raise ValueError("The source shell has no waterline through this block.")
        half, start, end, trims, bridges = _join_half(segments, "waterline")
        if max(abs(v - x) for v, x in zip(sorted((start.x, end.x)), (x0, x1))) > 0.05:
            raise ValueError(
                "The actual local waterline does not reach both block end planes."
            )
        ends = [cq.Edge.makeLine(p, cq.Vector(p.x, -p.y, p.z)) for p in (start, end)]
        edges = [*half, *(e.mirror("XZ") for e in half), *ends]
        wire = cq.Wire.assembleEdges(edges)
        if len(wire.Edges()) != len(edges) or not wire.IsClosed() or not wire.isValid():
            raise ValueError(
                "The clipped source waterline did not form one closed wire."
            )
        face = cq.Face.makeFromWires(wire)
        if not face.isValid() or face.Area() <= 0:
            raise ValueError("The clipped waterline did not bound a valid planar face.")
        self._cuts[key] = wire
        self.cut_evidence[f"block_waterline:{z_m:g}:{aft:g}:{fore:g}"] = {
            "level_m": z_m,
            "block_x_m": [aft, fore],
            "native_clipped_half_edges": len(segments),
            "half_patch_trims_m": trims,
            "half_patch_bridges_m": bridges,
            "transverse_closure_lengths_m": [e.Length() / MM for e in ends],
            "area_m2": face.Area() / MM**2,
        }
        return wire

    @property
    def available_stations(self):
        candidates = [
            10,
            25,
            45,
            65,
            85,
            105,
            125,
            145,
            165,
            180,
            185,
            190,
            195,
            200,
            205,
            210,
            215,
            220,
            225,
        ]
        usable = []
        for x in candidates:
            try:
                self.section_at(x)
            except ValueError:
                continue
            usable.append(x)
        return usable
