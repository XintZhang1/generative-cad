"""Spool detailing and geometric inspection of a civilian KCS concept pipe gallery.

Layout, port locations and plate penetrations are in ship coordinates, metres.
OCCT solids returned by build_piping are in millimetres.
"""

from hashlib import sha256
import json
from math import acos, cos, pi, sin, tan
from pathlib import Path
from urllib.request import urlopen

import numpy as np


REVISION = "0f20871bdb7f0e32448d7a641c5e064322a92c5b"
SOURCE = "https://raw.githubusercontent.com/oddtopus/flamingo/" + REVISION + "/"
REFERENCE = Path(__file__).resolve().parent / "naval_data" / "flamingo"
VALVE = "shapes/butterflyValves/btflyDN80.step"
FILES = {
    "LICENSE": "da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768",
    "README.md": "20fdd3083190d933e1ebb334fb111c17e7ced042ccf29ec6a9022bfd30242eda",
    "tables/Pipe_SCH-STD.csv": "0924fffef6e5d6c6fbabb299f1820914491f630c3a66d4ba0aae0a6a13511bf1",
    "tables/Elbow_SCH-STDlongRad.csv": "c3e7c7b31c4e3d705d4babf1cf827593156f2eb16a8b3e6486e5f513435cffaf",
    "tables/Flange_DIN-PN16.csv": "83b870dea518f9d93e4e090ffbbf964dfd28d9ec86ddc874ff0d36feca4ca0ad",
    "tables/Reduct_SCH-STD.csv": "b5438b1d51c0e342585bc614a2874714e80385d65565d95beab8b33c18e8079d",
    "tables/Valve_butterfly.csv": "ae55f440a57b84cc49658f43cdff4a9d0178ff977c614fa043a8df1d00dcad21",
    VALVE: "717c1387a65a3e7f055a3a1e13669b265eb963e083d1b3eeab1cefa978dc0e33",
}
PIPE = {"DN100": (0.1143, 0.00602), "DN80": (0.0889, 0.00549)}
BEND = 0.142875
REDUCER = 0.102
VALVE_FACE = 0.046
GASKET = 0.002
FLANGE = {
    "od": 0.200,
    "bore": 0.0905,
    "pcd": 0.160,
    "hole": 0.018,
    "count": 8,
    "t": 0.020,
}


def fetch_reference(directory=REFERENCE):
    """Fetch immutable original files, including the upstream LGPL-3.0 license."""
    for name, digest in FILES.items():
        path = Path(directory) / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(SOURCE + name, timeout=45) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Reference digest mismatch for " + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = {
        "project": "Flamingo Workbench",
        "repository": "https://github.com/oddtopus/flamingo",
        "revision": REVISION,
        "license": "LGPL-3.0, see LICENSE",
        "files": [
            {"file": k, "source": SOURCE + k, "sha256": v} for k, v in FILES.items()
        ],
    }
    (Path(directory) / "SOURCES.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


def unit(vector):
    magnitude = np.linalg.norm(vector)
    if magnitude < 1e-9:
        raise ValueError("A pipe direction has zero length")
    return vector / magnitude


def clocking(axis):
    up = (0, 0, 1) if abs(axis[2]) < 0.99 else (0, 1, 0)
    x = unit(np.cross(up, axis))
    return x, np.cross(axis, x)


def rounded_segments(points, radius_m=BEND):
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Bend radius must be a positive length")
    points = np.asarray(points, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("Route needs finite 3D waypoints")
    directions = [unit(b - a) for a, b in zip(points, points[1:])]
    start = points[0]
    result = []
    for i, corner in enumerate(points[1:-1]):
        incoming, outgoing = directions[i : i + 2]
        angle = acos(np.clip(incoming @ outgoing, -1.0, 1.0))
        if angle < 1e-7:
            continue
        if angle > pi - 1e-6:
            raise ValueError("A reversing corner needs an explicit return bend")
        trim = radius_m * tan(angle / 2)
        a, b = corner - incoming * trim, corner + outgoing * trim
        if (a - start) @ incoming <= 0.001:
            raise ValueError("Too little straight length between adjacent bends")
        center = a + radius_m * unit(outgoing - incoming * cos(angle))
        mid = center + radius_m * unit(a + b - 2 * center)
        result.extend(
            [
                ("straight", start, a, incoming, incoming, None),
                ("elbow", a, b, incoming, outgoing, mid),
            ]
        )
        start = b
    if (points[-1] - start) @ directions[-1] <= 0.001:
        raise ValueError("Too little straight length at pipe exit")
    result.append(("straight", start, points[-1], directions[-1], directions[-1], None))
    return result


def layout(
    x_frames_m,
    y_m,
    z_pipe_m,
    deck_z_m,
    *,
    route_points=None,
    line_dn="DN100",
    valve_station=True,
    bend_radius_m=None,
    clearance_m=0.040,
    system=None,
    id_prefix=None,
    upstream_divisions_m=(),
):
    if line_dn not in PIPE or not np.isfinite(clearance_m) or clearance_m <= 0:
        raise ValueError(
            "Specify a catalogued pipe bore and positive diametral frame clearance"
        )
    radius = (
        (BEND if line_dn == "DN100" else 0.111125)
        if bend_radius_m is None
        else bend_radius_m
    )
    if radius <= PIPE[line_dn][0] / 2:
        raise ValueError("Bend centerline radius must clear the pipe outside radius")
    prefix = id_prefix or ("BL" if line_dn == "DN100" else "SW")
    frames = np.asarray(x_frames_m, dtype=float)
    divisions = np.asarray(upstream_divisions_m, dtype=float)
    keepout = np.concatenate((frames, divisions))
    if not np.isfinite(divisions).all():
        raise ValueError("Division station coordinates must be finite")
    if len(frames) < 3 or not np.all(np.isfinite(frames)) or min(np.diff(frames)) <= 0:
        raise ValueError("Supply at least three distinct increasing frame positions")
    if not np.isfinite([y_m, z_pipe_m, deck_z_m]).all() or z_pipe_m - deck_z_m < 0.16:
        raise ValueError("Support needs a positive installation height above the deck")
    if route_points is None:
        xturn = (frames[0] + frames[1]) / 2
        route_points = [
            (frames[0] - 0.65, y_m, z_pipe_m),
            (xturn, y_m, z_pipe_m),
            (xturn, y_m + 0.55, z_pipe_m),
            (frames[-1] + 0.75, y_m + 0.55, z_pipe_m),
        ]
    segments = rounded_segments(route_points, radius)
    items, flow = [], []

    def component(kind, a, b, u, v, dn, end_dn=None, **attrs):
        tag = f"{prefix}-{len(items) + 1:03}"
        item = dict(
            id=tag,
            kind=kind,
            dn=dn,
            end_dn=end_dn or dn,
            a_m=a.tolist(),
            b_m=b.tolist(),
            axis_a=u.tolist(),
            axis_b=v.tolist(),
            **attrs,
        )
        items.append(item)
        return item

    station_index, center = None, None
    if valve_station:
        for index in reversed(range(len(segments))):
            kind, a, b, _, _, _ = segments[index]
            if kind != "straight":
                continue
            for f in (0.58, 0.42, 0.72, 0.28, 0.84):
                q = a + (b - a) * f
                if (
                    min(np.linalg.norm(q - a), np.linalg.norm(b - q)) > 0.38
                    and min(abs(keepout - q[0])) > 0.35
                    and all(q[0] > x + 0.35 for x in divisions)
                ):
                    station_index, center = index, q
                    break
            if center is not None:
                break
        if center is None:
            raise ValueError(
                "No unobstructed straight bay for the removable isolation valve"
            )
    dn = line_dn
    for index, (kind, a, b, u, v, mid) in enumerate(segments):
        if index != station_index:
            attrs = (
                {"mid_m": mid.tolist(), "radius_m": radius} if mid is not None else {}
            )
            flow.append(component(kind, a, b, u, v, dn, **attrs))
            continue
        c0, c1 = center - u * VALVE_FACE / 2, center + u * VALVE_FACE / 2
        g0, g1 = c0 - u * GASKET, c1 + u * GASKET
        if dn == "DN100":
            r1 = c0 - u * 0.18
            r0 = r1 - u * REDUCER
            flow.append(component("straight", a, r0, u, u, dn))
            flow.append(component("reducer", r0, r1, u, u, dn, "DN80"))
            a, dn = r1, "DN80"
        for part, start, end in (
            ("straight", a, g0),
            ("gasket", g0, c0),
            ("valve", c0, c1),
            ("gasket", c1, g1),
            ("straight", g1, b),
        ):
            flow.append(component(part, start, end, u, u, dn))
        for start, end in ((g0 - u * FLANGE["t"], g0), (g1, g1 + u * FLANGE["t"])):
            component("flange", start, end, u, u, dn)
    ports = []
    for item in flow:
        for end, sign in (("a", -1), ("b", 1)):
            ports.append(
                dict(
                    id=item["id"] + "." + end,
                    owner=item["id"],
                    center_m=item[end + "_m"],
                    outward=(sign * np.asarray(item["axis_" + end])).tolist(),
                )
            )
    joints = [
        dict(upstream=a["id"] + ".b", downstream=b["id"] + ".a")
        for a, b in zip(flow, flow[1:])
    ]

    def crossing(x):
        matches = []
        for item in flow:
            p, q = np.asarray(item["a_m"]), np.asarray(item["b_m"])
            if (
                item["kind"] == "straight"
                and abs(item["axis_a"][0]) > 0.9999
                and min(p[0], q[0]) + 0.015 < x < max(p[0], q[0]) - 0.015
            ):
                matches.append((item, p + (q - p) * ((x - p[0]) / (q[0] - p[0]))))
        if len(matches) != 1:
            raise ValueError(
                f"Frame at {x:g} m must intersect one straight spool normally"
            )
        return matches[0]

    penetrations = []
    for i, x in enumerate(frames):
        line, p = crossing(x)
        od = PIPE[line["dn"]][0]
        penetrations.append(
            dict(
                id=f"{prefix}-P{i + 1:02}",
                pipe=line["id"],
                plane_x_m=float(x),
                center_m=p.tolist(),
                pipe_od_m=od,
                hole_diameter_m=od + clearance_m,
                interface="Non-watertight internal frame clearance opening",
            )
        )
    supports = []
    for i, (lo, hi) in enumerate(zip(frames, frames[1:])):
        count = max(1, int(np.ceil((hi - lo) / 2.0)))
        for k in range(count):
            p0, p1 = lo + (hi - lo) * k / count, lo + (hi - lo) * (k + 1) / count
            for fraction in (0.34, 0.72, 0.18, 0.85):
                x = p0 + (p1 - p0) * fraction
                try:
                    line, p = crossing(x)
                except ValueError:
                    continue
                if (
                    min(abs(x - keepout)) < 0.10
                    or (center is not None and abs(x - center[0]) < 0.40)
                    or min(abs(x - np.array([line["a_m"][0], line["b_m"][0]]))) < 0.10
                ):
                    continue
                tag = f"{prefix}-S{i + 1:02}-{k + 1}"
                supports.append(
                    dict(
                        id=tag,
                        pipe=line["id"],
                        center_m=p.tolist(),
                        deck_z_m=deck_z_m,
                        pipe_od_m=PIPE[line["dn"]][0],
                    )
                )
                break
            else:
                raise ValueError(
                    "No straight spool available for a deck saddle in a support bay"
                )
    return dict(
        system=system
        or (
            "Civil ballast transfer branch"
            if line_dn == "DN100"
            else "Pump service cooling water"
        ),
        nominal_size=line_dn,
        valve_station=bool(valve_station),
        bend_radius_m=radius,
        diametral_clearance_m=clearance_m,
        units="m",
        items=items,
        ports=ports,
        joints=joints,
        flow=[p["id"] for p in flow],
        penetrations=penetrations,
        supports=supports,
        open_ends=[ports[0]["id"], ports[-1]["id"]],
        route_points=np.asarray(route_points).tolist(),
        reference_revision=REVISION,
    )


def tube(cq, od, bore, a, direction, length):
    return cq.Solid.makeCylinder(od / 2, length, a, direction).cut(
        cq.Solid.makeCylinder(bore / 2, length, a, direction)
    )


def saddle(cq, spec):
    x, y, z = np.asarray(spec["center_m"]) * 1000
    floor = spec["deck_z_m"] * 1000
    r = spec["pipe_od_m"] * 500
    foot = cq.Solid.makeBox(100, 180, 10, (x - 50, y - 90, floor))
    for dy in (-65, 65):
        foot = foot.cut(cq.Solid.makeCylinder(7, 10, (x, y + dy, floor)))
    height = z - r - floor - 10
    post = cq.Solid.makeBox(66, 10, height, (x - 33, y - 5, floor + 10))
    rim = tube(cq, 2 * r + 12, 2 * r, (x - 35, y, z), (1, 0, 0), 70)
    bottom = cq.Solid.makeBox(72, 2 * r + 18, r + 9, (x - 36, y - r - 9, z - r - 9))
    return foot.fuse(post, rim.intersect(bottom)).clean()


def build_piping(plan, reference=REFERENCE):
    import cadquery as cq

    valve_file = Path(reference) / VALVE
    if (
        not valve_file.is_file()
        or sha256(valve_file.read_bytes()).hexdigest() != FILES[VALVE]
    ):
        raise ValueError(
            "Verified DN80 STEP missing; run naval_piping.fetch_reference()"
        )
    shapes = {}
    for item in plan["items"]:
        a, b = np.asarray(item["a_m"]) * 1000, np.asarray(item["b_m"]) * 1000
        u = tuple(item["axis_a"])
        length = float(np.linalg.norm(b - a))
        od, t = PIPE[item["dn"]]
        od, bore = od * 1000, (od - 2 * t) * 1000
        k = item["kind"]
        if k == "straight":
            obj = tube(cq, od, bore, tuple(a), u, length)
        elif k == "elbow":
            arc = cq.Edge.makeThreePointArc(
                tuple(a), tuple(np.asarray(item["mid_m"]) * 1000), tuple(b)
            )
            outer = cq.Wire.makeCircle(od / 2, tuple(a), u)
            inner = cq.Wire.makeCircle(bore / 2, tuple(a), u)
            obj = cq.Solid.sweep(outer, [inner], arc)
        elif k == "reducer":
            od2, t2 = PIPE[item["end_dn"]]
            obj = cq.Solid.makeCone(od / 2, 500 * od2, length, tuple(a), u).cut(
                cq.Solid.makeCone(bore / 2, 500 * (od2 - 2 * t2), length, tuple(a), u)
            )
        elif k == "gasket":
            obj = tube(cq, 140, 80, tuple(a), u, length)
        elif k == "flange":
            obj = tube(
                cq, FLANGE["od"] * 1000, FLANGE["bore"] * 1000, tuple(a), u, length
            )
            across, up = clocking(u)
            for j in range(FLANGE["count"]):
                phase = (j + 0.5) * 2 * pi / FLANGE["count"]
                point = a + 500 * FLANGE["pcd"] * (
                    cos(phase) * across + sin(phase) * up
                )
                obj = obj.cut(
                    cq.Solid.makeCylinder(FLANGE["hole"] * 500, length, tuple(point), u)
                )
        elif k == "valve":
            obj = cq.importers.importStep(str(valve_file)).val()
            across, _ = clocking(u)
            obj = obj.moved(cq.Plane(tuple(a), tuple(across), u).location)
        else:
            raise ValueError("Unknown piping component " + k)
        shapes[item["id"]] = obj
    shapes.update({s["id"]: saddle(cq, s) for s in plan["supports"]})
    return shapes


def audit_piping(plan, shapes, *, frame_shapes=None):
    """Independently inspect delivered B-reps; optional frames are keyed by opening ID."""
    import cadquery as cq

    checks = {}

    def record(key, passed, value):
        checks[key] = {"passed": bool(passed), "observed": value}

    def inside(shape, point):
        return any(s.isInside(cq.Vector(*point), 1e-5) for s in shape.Solids())

    items = {i["id"]: i for i in plan["items"]}
    ports = {p["id"]: p for p in plan["ports"]}
    for tag, shape in shapes.items():
        vol = shape.Volume()
        record(
            tag + ".valid",
            shape.isValid() and bool(shape.Solids()) and vol > 0,
            float(vol) / 1e9,
        )
    for p in ports.values():
        item = items[p["owner"]]
        shape = shapes[item["id"]]
        axis = np.asarray(p["outward"])
        center = np.asarray(p["center_m"]) * 1000 - axis * 0.25
        perpendicular = unit(
            np.cross(axis, (0, 1, 0) if abs(axis[1]) < 0.85 else (0, 0, 1))
        )
        transverse = np.cross(axis, perpendicular)
        dn = item["dn"] if p["id"].endswith(".a") else item["end_dn"]
        od, wall = PIPE[dn]
        radius = 50.0 if item["kind"] in ("valve", "gasket") else 500 * (od - wall)
        wall_hits = sum(
            inside(shape, center + direction * radius)
            for direction in (perpendicular, -perpendicular, transverse, -transverse)
        )
        open_axis = not inside(shape, center)
        record(
            p["id"] + ".open_annulus",
            open_axis and wall_hits == 4,
            {"open_axis": open_axis, "wall_samples": wall_hits},
        )
    for pair in plan["joints"]:
        a, b = ports[pair["upstream"]], ports[pair["downstream"]]
        dist = shapes[a["owner"]].distance(shapes[b["owner"]])
        gap = np.linalg.norm(np.asarray(a["center_m"]) - b["center_m"])
        alignment = np.dot(a["outward"], b["outward"])
        record(
            a["id"] + "~" + b["id"],
            dist < 0.02 and gap < 0.00002 and alignment < -0.9999,
            {
                "brep_gap_mm": round(dist, 6),
                "datum_gap_mm": round(gap * 1000, 6),
                "opposed_axes": float(alignment),
            },
        )
    for row in plan["items"]:
        tag = row["id"]
        obj = shapes[tag]
        a, b = np.asarray(row["a_m"]) * 1000, np.asarray(row["b_m"]) * 1000
        if row["kind"] in ("straight", "reducer"):
            d0, t0 = PIPE[row["dn"]]
            d1, t1 = PIPE[row["end_dn"]]
            i0, i1 = d0 - 2 * t0, d1 - 2 * t1
            length = np.linalg.norm(b - a) / 1000
            metal = (
                pi
                * length
                / 12
                * (d0 * d0 + d0 * d1 + d1 * d1 - i0 * i0 - i0 * i1 - i1 * i1)
            )
            ratio = obj.Volume() / (metal * 1e9)
            record(
                tag + ".spool_wall",
                abs(ratio - 1) < 1e-4
                and all(not inside(obj, a + (b - a) * f) for f in (0.25, 0.5, 0.75)),
                {"metal_volume_ratio": float(ratio)},
            )
        if row["kind"] == "flange":
            mid = (a + b) / 2
            voids = 0
            across, up = clocking(row["axis_a"])
            for i in range(FLANGE["count"]):
                ang = (i + 0.5) * 2 * pi / FLANGE["count"]
                v = cos(ang) * across + sin(ang) * up
                c = mid + v * FLANGE["pcd"] * 500
                if not inside(obj, c) and inside(
                    obj, c + v * (500 * FLANGE["hole"] + 1)
                ):
                    voids += 1
            record(
                tag + ".bolt_circle",
                voids == FLANGE["count"],
                {"through_centers_with_ligament": voids},
            )
        if row["kind"] == "elbow":
            mid = np.asarray(row["mid_m"]) * 1000
            od, t = PIPE[row["dn"]]
            angle = acos(np.clip(np.dot(row["axis_a"], row["axis_b"]), -1, 1))
            expected = pi * (od * t - t * t) * (row["radius_m"] * angle) * 1e9
            ratio = obj.Volume() / expected
            record(
                tag + ".bent_bore",
                not inside(obj, mid) and abs(ratio - 1) < 1e-4,
                {"metal_volume_ratio": ratio},
            )
    for s in plan["supports"]:
        seat = shapes[s["id"]]
        pipe = shapes[s["pipe"]]
        gap = seat.distance(pipe)
        intrusion = seat.intersect(pipe).Volume()
        floor = seat.BoundingBox().zmin / 1000
        record(
            s["id"] + ".seat",
            gap < 0.03 and intrusion < 1 and abs(floor - s["deck_z_m"]) < 0.00002,
            {"brep_gap_mm": gap, "overlap_mm3": intrusion, "foot_z_m": floor},
        )
    for p in plan["penetrations"]:
        shape = shapes[p["pipe"]]
        c = np.asarray(p["center_m"]) * 1000
        radius = p["pipe_od_m"] * 500
        d = np.asarray((0, 1, 0))
        located = (
            not inside(shape, c)
            and inside(shape, c + (radius - 1) * d)
            and not inside(shape, c + (radius + 1) * d)
        )
        record(
            p["id"] + ".transit",
            located and p["hole_diameter_m"] > p["pipe_od_m"],
            p["center_m"],
        )
        if frame_shapes is not None:
            frame = frame_shapes[p["id"]]
            directions = [
                np.array((0, cos(i * pi / 4), sin(i * pi / 4))) for i in range(8)
            ]
            r = p["hole_diameter_m"] * 500
            clear = all(not inside(frame, c + (r - 1) * v) for v in directions)
            rim = sum(inside(frame, c + (r + 2) * v) for v in directions)
            overlap = frame.intersect(shape).Volume()
            record(
                p["id"] + ".frame_opening",
                clear and rim == 8 and overlap < 1,
                {"clear": clear, "rim_samples": rim, "overlap_mm3": overlap},
            )
    return {
        "passed": all(c["passed"] for c in checks.values()),
        "frame_solids_inspected": frame_shapes is not None,
        "checks": checks,
    }
