"""Resolve pipe routes from the source work package."""


import math
from naval_program import resolve_dimensions, symbol_value
from naval_piping import layout


def resolve_ops(program, bindings, *, quantities=None):
    values = resolve_dimensions(program, bindings, quantities=quantities)

    def decode(arg):
        if isinstance(arg, list):
            return [decode(v) for v in arg]
        if isinstance(arg, str) and arg.startswith(("$", "-$")):
            return symbol_value(arg, values)
        return arg

    return [
        (s["id"], r["id"], r["op"], {k: decode(v) for k, v in r["args"].items()})
        for s in program["stages"]
        for r in s["ops"]
    ]


def drawing_stations(bindings):
    return sorted(v for k, v in bindings.items() if k.startswith("station_"))


def pipe_plan(args, b, spool=None):
    system = args["system"]
    if system not in ("ballast", "service_water"):
        raise ValueError(
            "The drawing calls for independent systems named ballast and service_water."
        )
    p = args["points"]
    sign = 1 if system == "ballast" else -1
    key = "ballast" if sign == 1 else "water"
    if (
        len(p) < 4
        or not math.isclose(p[0][0], b["line_aft"])
        or not math.isclose(p[-1][0], b["line_fore"])
    ):
        raise ValueError(
            f"{system}: route must include an offset inside the section and span both drawing ports."
        )
    if not all(sign * y > 0 and math.isclose(z, b[key + "_z"]) for x, y, z in p):
        raise ValueError(
            f"{system}: check the lane sign and pipe elevation against the drawing."
        )
    if {round(abs(y), 8) for _, y, _ in p} != {
        round(b[n], 8) for n in ("lane_inner", "lane_outer")
    }:
        raise ValueError(
            f"{system}: use both lane_inner and lane_outer at the specified side."
        )
    for start, end in zip(p, p[1:]):
        if not math.isclose(start[1], end[1]) and not (
            math.isclose(start[0], end[0])
            and any(math.isclose(start[0], b[j]) for j in ("jog_a", "jog_b"))
        ):
            raise ValueError(
                f"{system}: make the lateral offset in a designated jog bay."
            )
    if min(p[-1][0] - p[-2][0], p[1][0] - p[0][0]) <= 0:
        raise ValueError("End runs must progress axially towards the bow.")
    if spool and not all(
        math.isclose(spool[field], b[key + "_" + sym])
        for field, sym in (
            ("outer_diameter", "od"),
            ("wall", "wall"),
            ("bend_radius", "bend"),
        )
    ):
        raise ValueError(
            f"{system}: use the supplied, matching OD, wall and bend radius."
        )
    return layout(
        drawing_stations(b),
        p[0][1],
        p[0][2],
        b["platform_top"],
        route_points=p,
        line_dn="DN100" if sign == 1 else "DN80",
        bend_radius_m=b[key + "_bend"],
        clearance_m=b["diametral_clearance"],
        system=system,
        id_prefix="BL" if sign == 1 else "SW",
        upstream_divisions_m=(b["divider_station"],),
    )
