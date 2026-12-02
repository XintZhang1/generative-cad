"""Generate and verify a four-stage program against the designated source hull."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import cadquery as cq
from naval_hull import Hull
from naval_program import generate_program, resolve_dimensions, symbol_value
from naval_piping import PIPE, layout
from surface_reference import inspect_reference


DRAWING = Path(__file__).parent / "examples" / "kcs_shoulder.json"
STAGE_HINTS = {
    "GA": "Release the transverse contours at station_alpha, station_bravo, station_charlie, station_delta, station_echo, station_foxtrot and divider_station. Release a waterline at platform_top and another at upper_deck_top. Their feature IDs must be reusable in detailing. The following stage develops the actual frames and plates.",
    "DETAIL": "Release the complete structure for the committed contours: frame_depth and frame_gauge at each designated frame, divider_gauge at divider_station, platform_gauge and upper_deck_gauge at their respective levels. On both port and starboard place reinforcement at lower_stringer_z and upper_stringer_z, spanning block_aft through block_fore with stringer_width and stringer_gauge.",
    "PRODUCTION": "Release both named routes, their catalogue spools and BOTH openings on the same division. Use lane_inner and lane_outer with the appropriate side sign and ports line_aft / line_fore. A lateral jog may use jog_a or jog_b. The catalogue positions the isolation valves and ballast reducer downstream of divider_station; the division crosses straight primary pipe in both systems. Preserve the first opening by referencing its returned host when cutting the second. Derive each opening as the sum of the traversing pipe OD and diametral_clearance. Outfitting releases the inlet flanges.",
    "OUTFIT": "Release an independently named inlet flange at the start of each committed spool, using each system's own flange OD and flange thickness drawing symbols.",
}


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


def _pipe_at_divider(plan, x):
    items = [
        p
        for p in plan["items"]
        if p["id"] in plan["flow"]
        and min(p["a_m"][0], p["b_m"][0]) < x < max(p["a_m"][0], p["b_m"][0])
    ]
    if (
        len(items) != 1
        or items[0]["kind"] != "straight"
        or abs(items[0]["axis_a"][0]) < 0.9999
    ):
        raise ValueError(
            f"{plan['system']}: divider_station must cross a single straight pipe normally, clear of the valve, reducer and bends; review the final jog bay."
        )
    return items[0]


def check_drawing(program, b, source, cache, *, quantities=None):
    stage = program["stages"][-1]["id"]
    expected_stations = {
        value: name for name, value in b.items() if name.startswith("station_")
    }
    expected_decks = {
        b["platform_top"]: "platform_gauge",
        b["upper_deck_top"]: "upper_deck_gauge",
    }
    expected_longs = {
        (side, b[level])
        for side in ("port", "starboard")
        for level in ("lower_stringer_z", "upper_stringer_z")
    }
    systems = {"ballast", "service_water"}
    objects, plans, used_sections = {}, {}, {}
    frames, decks, longs, dividers, spools, fittings, holes = [], [], [], [], [], [], []
    cumulative_cuts = {}
    for _, name, op, a in resolve_ops(program, b, quantities=quantities):
        if op in ("INTERSECT_STATION", "INTERSECT_WATERLINE"):
            axis, pos = ("X", a["x"]) if "x" in a else ("Z", a["z"])
            key = (axis, pos)
            if key not in cache:
                wire = (
                    source.section_at(pos)
                    if axis == "X"
                    else source.waterplane_in_block(
                        pos, (b["block_aft"], b["block_fore"])
                    )
                )
                face = cq.Face.makeFromWires(wire)
                if (
                    not wire.IsClosed()
                    or not wire.isValid()
                    or not face.isValid()
                    or face.Area() <= 0
                ):
                    raise ValueError(
                        f"{name}: the native shell contour does not bound a valid closed planar face."
                    )
                cache[key] = {
                    "axis": axis,
                    "position_m": pos,
                    "actual_section_edges": len(wire.Edges()),
                    "area_m2": face.Area() / 1e6,
                    "closed": True,
                }
            used_sections[key] = cache[key]
        elif op == "FRAME_FROM_SECTION":
            x = objects[a["section"][1:]]["x"]
            if (
                x not in expected_stations
                or not math.isclose(a["width"], b["frame_depth"])
                or not math.isclose(a["thickness"], b["frame_gauge"])
            ):
                raise ValueError(
                    f"{name}: use a designated frame station, frame_depth and frame_gauge."
                )
            frames.append(x)
        elif op == "DECK_FROM_WATERLINE":
            z = objects[a["waterline"][1:]]["z"]
            if z not in expected_decks or not math.isclose(
                a["thickness"], b[expected_decks[z]]
            ):
                raise ValueError(
                    f"{name}: use the corresponding platform_gauge or upper_deck_gauge at its drawing level."
                )
            decks.append(z)
        elif op == "BULKHEAD_FROM_SECTION":
            if not math.isclose(
                objects[a["section"][1:]]["x"], b["divider_station"]
            ) or not math.isclose(a["thickness"], b["divider_gauge"]):
                raise ValueError(
                    f"{name}: the division uses divider_station and divider_gauge."
                )
            dividers.append(name)
            cumulative_cuts[name] = []
        elif op == "LONGITUDINAL_ON_SHELL":
            pair = (a["side"], a["z"])
            if (
                pair not in expected_longs
                or not math.isclose(a["width"], b["stringer_width"])
                or not math.isclose(a["thickness"], b["stringer_gauge"])
            ):
                raise ValueError(
                    f"{name}: use the drawing stringer levels, stringer_width and stringer_gauge."
                )
            if not math.isclose(a["start_x"], b["block_aft"]) or not math.isclose(
                a["end_x"], b["block_fore"]
            ):
                raise ValueError(
                    "Longitudinals must cover the block's aft and forward cut planes."
                )
            longs.append(pair)
        elif op == "ROUTE_PIPE":
            if any(entry["system"] == a["system"] for entry in plans.values()):
                raise ValueError(f"{name}: each system has one independent route.")
            plans[name] = pipe_plan(a, b)
            _pipe_at_divider(plans[name], b["divider_station"])
        elif op == "SPOOL":
            route = objects[a["route"][1:]]
            pipe_plan(route, b, a)
            spools.append(route["system"])
        elif op == "PASSAGE":
            parent, route = a["host"][1:], a["route"][1:]
            if parent not in cumulative_cuts:
                raise ValueError(
                    f"{name}: cut the transverse division or its revised output."
                )
            item = _pipe_at_divider(plans[route], b["divider_station"])
            system = plans[route]["system"]
            if not math.isclose(
                a["diameter"], PIPE[item["dn"]][0] + b["diametral_clearance"]
            ):
                size = "ballast_od" if item["dn"] == "DN100" else "water_od"
                raise ValueError(
                    f"{system}: divider_station crosses straight pipe with OD {size}. Derive its opening diameter as the sum of {size} and diametral_clearance."
                )
            cumulative_cuts[name] = [*cumulative_cuts[parent], system]
            holes.append(
                {
                    "feature": name,
                    "host": parent,
                    "system": system,
                    "diameter_m": a["diameter"],
                }
            )
        elif op == "OUTFIT_FITTING":
            route = objects[objects[a["spool"][1:]]["route"][1:]]
            key = "ballast" if route["system"] == "ballast" else "water"
            if not (
                a["end"] == "start"
                and a["kind"] == "flange"
                and math.isclose(a["outer_diameter"], b[key + "_flange_od"])
                and math.isclose(a["thickness"], b[key + "_flange_thickness"])
            ):
                raise ValueError("Use a catalogue inlet slip-on flange on each line.")
            fittings.append(route["system"])
        objects[name] = a
    missing = []
    for x, label in {
        **expected_stations,
        b["divider_station"]: "divider_station",
    }.items():
        if ("X", x) not in used_sections:
            missing.append("transverse section at " + label)
    for label in ("platform_top", "upper_deck_top"):
        if ("Z", b[label]) not in used_sections:
            missing.append("waterline at " + label)
    if stage != "GA":
        if Counter(frames) != Counter(expected_stations.keys()):
            missing.append("exactly one frame per designated frame station")
        if Counter(decks) != Counter(expected_decks.keys()):
            missing.append("exactly one plate at each of the two deck levels")
        if Counter(longs) != Counter(expected_longs):
            missing.append(
                "reinforcement on each side at each designated stringer level"
            )
        if len(dividers) != 1:
            missing.append("one plate division at divider_station")
    if stage in ("PRODUCTION", "OUTFIT"):
        if Counter(spools) != Counter(systems):
            missing.append("an independent catalogue spool for each system")
        if len(holes) != 2 or not any(
            Counter(cuts) == Counter(systems) for cuts in cumulative_cuts.values()
        ):
            missing.append(
                "two distinct line passages chained through the same revised division"
            )
    if stage == "OUTFIT" and Counter(fittings) != Counter(systems):
        missing.append("one catalogue inlet flange for each spool")
    if missing:
        raise ValueError(
            f"{stage} drawing release requires " + ", ".join(missing) + "."
        )
    return {
        "passed": True,
        "stage": stage,
        "source_sections": list(used_sections.values()),
        "frame_stations_m": frames,
        "deck_levels_m": decks,
        "longitudinals": sorted(longs),
        "division_features": dividers,
        "spool_systems": sorted(spools),
        "division_passages": holes,
        "inlet_flange_systems": sorted(fittings),
    }


def drawing_source(path):
    """Return the native hull identity and keep any ZIP container provenance local."""
    path = Path(path)
    source = Hull.from_file(path)
    metadata = source.metadata
    topology = inspect_reference(path, source.shape)
    topology.update(
        file=Path(metadata["member"]).name,
        sha256=metadata["native_sha256"],
        axes="metres, +X toward bow, +Y port, +Z up. Original port side mirrored for full assembly.",
        representation="native rational B-spline shell, use exact plane sections",
    )
    archive = None
    if path.suffix.lower() == ".zip":
        archive = {
            "file": path.name,
            "member": metadata["member"],
            "sha256": metadata["archive_or_file_sha256"],
        }
    return source, topology, archive


def main(argv=None, *, drawing=DRAWING, transport=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hull", type=Path, help="KCS IGES, STEP or the original hull ZIP.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["assist", "teacher"], default="assist")
    p.add_argument(
        "--resume",
        type=Path,
        help="Recheck signed-off or previously rejected model responses from this run against the current drawing.",
    )
    args = p.parse_args(argv)
    doc = json.loads(drawing.read_bytes())
    source, topology, archive = drawing_source(args.hull)
    quantities = doc.get("quantities")
    cache = {}
    result = generate_program(
        doc["brief"],
        doc["bindings"],
        topology,
        args.out,
        mode=args.mode,
        attempts=5,
        quantities=quantities,
        source_archive=archive,
        transport=transport,
        stage_hints=STAGE_HINTS,
        resume=args.resume,
        check_stage=lambda program: check_drawing(
            program, doc["bindings"], source, cache, quantities=quantities
        ),
    )
    print(result["status"], result["directory"], result.get("diagnostic", ""))
    return int(result["status"] != "validated")


if __name__ == "__main__":
    raise SystemExit(main())
