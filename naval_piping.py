"""Pipe catalogue dimensions and spool centreline layout."""


from math import acos, cos, pi, tan
import numpy as np


REVISION = "0f20871bdb7f0e32448d7a641c5e064322a92c5b"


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


def unit(vector):
    magnitude = np.linalg.norm(vector)
    if magnitude < 1e-9:
        raise ValueError("A pipe direction has zero length")
    return vector / magnitude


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
