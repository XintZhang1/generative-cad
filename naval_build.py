"""Replay a validated ship-ir program into named production parts and drawings."""

import argparse
from contextlib import ExitStack
import csv
import errno
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory

import cadquery as cq
import numpy as np

from naval_acceptance import actual_cylinder, audit_assembly
from naval_hull import Hull
from naval_piping import PIPE, REFERENCE, build_piping, clocking, tube
from naval_program import _digest, validate_program
from verify_provider_run import read_program_files, verify
from naval_project import drawing_stations, pipe_plan, resolve_ops
from naval_structure import (
    bulkhead_from_section,
    cut_passage,
    deck_panels_from_waterline,
    export_plate_dxf,
    frame_from_section,
    longitudinal_on_shell,
    shell_patch,
    shell_section_template,
)


def dump(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def check_delivery_entry(path):
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    if reparse or stat.S_ISLNK(info.st_mode):
        raise ValueError(f"Linked CAD delivery entry: {path.name}")
    if stat.S_ISDIR(info.st_mode):
        for entry in path.iterdir():
            check_delivery_entry(entry)
    elif not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Unsupported CAD delivery entry: {path.name}")


def publish_delivery(staged, out):
    from maintenance import lease

    check_delivery_entry(staged)
    if any(entry.name.rstrip(" .").casefold() == ".cad-publish.lock" for entry in staged.iterdir()):
        raise ValueError("A staged CAD file uses the reserved publication lock name")
    out = out.resolve()
    if not out.exists():
        with lease(out.parent / f".{out.name}.cad-create.lock") as acquired:
            if not acquired:
                raise BlockingIOError(f"Another build is publishing to {out}")
            if not out.exists():
                try:
                    staged.rename(out)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    with TemporaryDirectory(dir=out.parent) as temp:
                        local = Path(temp) / "delivery"
                        shutil.copytree(staged, local)
                        local.rename(out)
                return
    with lease(out / ".cad-publish.lock") as acquired:
        if not acquired:
            raise BlockingIOError(f"Another build is publishing to {out}")
        with TemporaryDirectory(dir=out, prefix=".cad-publish-") as temp:
            work = Path(temp)
            candidate = work / "candidate"
            with ExitStack() as restore_candidate:
                try:
                    staged.rename(candidate)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.copytree(staged, candidate)
                else:
                    restore_candidate.callback(candidate.rename, staged)
                install_delivery(candidate, out, work / "previous")
                restore_candidate.pop_all()


def install_delivery(staged, out, previous):
    receipt = Path("ai-provenance.json")
    files = sorted(p.relative_to(staged) for p in staged.rglob("*") if p.is_file())
    with ExitStack() as rollback:
        for name in (receipt, *(p for p in files if p != receipt)):
            target = out / name
            if not target.resolve().is_relative_to(out):
                raise ValueError(f"Delivery path outside the output directory: {name}")
            if target.exists() and target.samefile(out / ".cad-publish.lock"):
                raise ValueError("A staged CAD file targets the active publication lock")
            missing = []
            parent = target.parent
            while not parent.exists():
                missing.append(parent)
                parent = parent.parent
            for folder in reversed(missing):
                folder.mkdir()
                rollback.callback(folder.rmdir)
            if target.is_file():
                backup = previous / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.replace(backup)
                rollback.callback(backup.replace, target)
            if name != receipt:
                incoming = staged / name
                incoming.replace(target)
                rollback.callback(target.replace, incoming)
        if (staged / receipt).is_file():
            (staged / receipt).replace(out / receipt)
        rollback.pop_all()


def table(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def inlet_flange(plan, args):
    with (REFERENCE / "tables/Flange_DIN-PN16.csv").open() as file:
        spec = next(
            s
            for s in csv.DictReader(file, delimiter=";")
            if s["PSize"] == plan["nominal_size"]
        )
    d, bore, pitch, hole, thick = [float(spec[k]) for k in ("D", "d", "df", "f", "t")]
    count = int(spec["n"])
    if not math.isclose(d, args["outer_diameter"] * 1000) or not math.isclose(
        thick, args["thickness"] * 1000
    ):
        raise ValueError("Inlet flange differs from its selected catalogue entry.")
    start = np.array(plan["ports"][0]["center_m"]) * 1000
    axis = -np.array(plan["ports"][0]["outward"])
    across, up = clocking(axis)
    ring = tube(cq, d, bore, tuple(start), tuple(axis), thick)
    for i in range(count):
        angle = math.tau * (i + 0.5) / count
        p = start + pitch / 2 * (math.cos(angle) * across + math.sin(angle) * up)
        ring = ring.cut(cq.Solid.makeCylinder(hole / 2, thick, tuple(p), tuple(axis)))
    return ring, spec


def crossing(line, x):
    matches = []
    for item in line["items"]:
        a, b = np.asarray(item["a_m"]), np.asarray(item["b_m"])
        if (
            item["kind"] == "straight"
            and abs(item["axis_a"][0]) > 0.999999
            and min(a[0], b[0]) < x < max(a[0], b[0])
        ):
            matches.append(
                (item, (a + (b - a) * ((x - a[0]) / (b[0] - a[0]))).tolist())
            )
    if len(matches) != 1:
        raise ValueError(
            f"Division at {x} must cross exactly one normal straight in {line['system']}."
        )
    return matches[0]


def part(tag, kind, shape, group, op, **fields):
    if not shape.isValid() or not shape.Faces():
        raise ValueError(f"Invalid native result for {tag}")
    return dict(id=tag, kind=kind, shape=shape, group=group, operation=op, **fields)


def compile_block(hull, program, b, *, quantities=None):
    rows = resolve_ops(program, b, quantities=quantities)
    args = {name: a for _, name, _, a in rows}
    limits = (b["block_aft"], b["block_fore"])
    plans, lines, pieces, openings = {}, {}, {}, []
    for _, name, op, a in rows:
        if op == "SPOOL":
            route = a["route"][1:]
            plans[route] = pipe_plan(args[route], b, a)
            lines[name] = plans[route]
    parts = []
    piping = {}
    for spool, line in lines.items():
        pipe_parts = build_piping(line)
        piping.update(pipe_parts)
        for item in line["items"] + line["supports"]:
            tag, kind = item["id"], item.get("kind", "saddle")
            material = {"gasket": "gasket", "valve": "catalogue valve assembly"}.get(
                kind, "steel"
            )
            parts.append(
                part(
                    tag,
                    kind,
                    pipe_parts[tag],
                    "outfit" if kind == "saddle" else "piping",
                    spool,
                    material=material,
                    system=line["system"],
                    dn=item.get("dn", ""),
                )
            )
        openings.extend(dict(o, system=line["system"]) for o in line["penetrations"])
    for _, name, op, a in rows:
        if op in ("FRAME_FROM_SECTION", "BULKHEAD_FROM_SECTION"):
            x = args[a["section"][1:]]["x"]
            wire = hull.section_at(x)
            t = a["thickness"]
            if op == "FRAME_FROM_SECTION":
                bores = [o for o in openings if math.isclose(o["plane_x_m"], x)]
                shape = frame_from_section(
                    wire, a["width"], t, penetrations=bores, block_x=limits
                )
                kind = "frame"
                for o in bores:
                    o["host"] = name
            else:
                shape, kind = bulkhead_from_section(wire, t, block_x=limits), "bulkhead"
            pieces[name] = part(
                name,
                kind,
                shape,
                "structure",
                name,
                material="steel",
                thickness_m=t,
                station_m=x,
            )
        elif op == "PASSAGE":
            host = pieces.pop(a["host"][1:])
            line = plans[a["route"][1:]]
            x = host["station_m"]
            pipe, p = crossing(line, x)
            od = PIPE[pipe["dn"]][0]
            if not math.isclose(
                a["diameter"], od + line["diametral_clearance_m"], abs_tol=1e-8
            ):
                raise ValueError(
                    f"{name} bore does not match the as-placed spool {pipe['id']}."
                )
            shape = cut_passage(host["shape"], p, pipe["axis_a"], a["diameter"])
            pieces[name] = {**host, "shape": shape, "operation": name}
            openings.append(
                dict(
                    id=name,
                    host=host["id"],
                    plane_x_m=x,
                    pipe=pipe["id"],
                    system=line["system"],
                    center_m=p,
                    pipe_od_m=od,
                    hole_diameter_m=a["diameter"],
                )
            )
        elif op == "OUTFIT_FITTING":
            line = lines[a["spool"][1:]]
            flange, spec = inlet_flange(line, a)
            parts.append(
                part(
                    name,
                    "inlet flange",
                    flange,
                    "piping",
                    name,
                    material="steel",
                    system=line["system"],
                    dn=spec["PSize"],
                    bolt_holes=int(spec["n"]),
                )
            )
    members = list(pieces.values())
    cross_members = [p["shape"] for p in members]
    for _, name, op, a in rows:
        if op == "DECK_FROM_WATERLINE":
            z = args[a["waterline"][1:]]["z"]
            deck = deck_panels_from_waterline(
                hull.waterplane_in_block(z, limits),
                a["thickness"],
                limits,
                frame_shapes=cross_members,
            )
            members.extend(
                part(
                    f"{name}_{i:02}",
                    "deck",
                    s,
                    "deck",
                    name,
                    material="steel",
                    thickness_m=a["thickness"],
                    level_m=z,
                )
                for i, s in enumerate(deck, 1)
            )
        if op == "LONGITUDINAL_ON_SHELL":
            strip = longitudinal_on_shell(
                hull,
                a["side"],
                a["z"],
                a["start_x"],
                a["end_x"],
                a["width"],
                a["thickness"],
                limits,
            )
            segments = sorted(
                strip.cut(*cross_members).Solids(), key=lambda s: s.Center().x
            )
            if not segments:
                raise ValueError(f"All material removed from {name}")
            members.extend(
                part(
                    f"{name}_{i:02}",
                    "longitudinal",
                    s,
                    "structure",
                    name,
                    material="steel",
                    thickness_m=a["thickness"],
                    level_m=a["z"],
                )
                for i, s in enumerate(segments, 1)
            )
    members_by_id = {p["id"]: p for p in members}
    for o in openings:
        r = o["hole_diameter_m"] * 500
        wall = actual_cylinder(
            members_by_id[o["host"]]["shape"], np.array(o["center_m"]) * 1000, r
        )
        if not wall or abs(wall[1] - r) > 0.05 or wall[2] > 0.05:
            raise ValueError(f"Lost or misplaced bore {o['id']}")
        o["measured_radial_gap_mm"] = wall[1] - o["pipe_od_m"] * 500 - wall[2]
    patch = part(
        "KCS_block_skin",
        "surface",
        shell_patch(hull, limits),
        "hull",
        "source",
        material="moulded shell surface",
    )
    return [patch, *members, *parts], members, list(plans.values()), piping, openings


def color(row):
    if row["kind"] in ("valve", "flange", "inlet flange"):
        return "#d3a043"
    if row["group"] == "piping":
        return "#3089ac" if row["system"] == "service_water" else "#ba5b36"
    return {
        "hull": "#899fa8",
        "structure": "#658b85",
        "deck": "#a8abb3",
        "outfit": "#8d7860",
    }[row["group"]]


def colored_step(path, rows):
    assy = cq.Assembly(name=path.stem)
    for row in rows:
        c = color(row).lstrip("#")
        rgb = tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4))
        shape = row["shape"]
        # Keep the source trim curves in part space. STEP stores global placement
        # separately as a rigid product occurrence, including for imported fittings.
        assy.add(
            shape.located(cq.Location()),
            name=row["id"],
            loc=shape.location(),
            color=cq.Color(*rgb),
        )
    assy.export(str(path))


def export_piece(path, row):
    shape = row["shape"]
    if shape.location().wrapped.IsIdentity():
        cq.exporters.export(shape, str(path))
    else:
        colored_step(path, [row])


def design_for_views(title, rows):
    return {
        "title_zh": title,
        "longitudinal_axis": "X",
        "parts": [
            {"id": r["id"], "material": r["material"], "color": color(r)} for r in rows
        ],
        "instances": [
            {
                "id": r["id"],
                "part": r["id"],
                "group": r["group"],
                "translation_m": [0, 0, 0],
            }
            for r in rows
        ],
    }


def build(source, run, out, views=True):
    out.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = out if out.is_dir() else out.parent
    with TemporaryDirectory(dir=staging_parent, prefix=".cad-stage-") as temp:
        staged = Path(temp) / "delivery"
        passed = build_staged(source, run, staged, views)
        if passed:
            publish_delivery(staged, out)
        return passed


def build_staged(source, run, out, views):
    from time import perf_counter

    begin = perf_counter()
    program_files = read_program_files(run)
    inputs = json.loads(program_files["local_input.json"])
    program = json.loads(program_files["program.json"])
    proof = json.loads(program_files["result.json"])
    if (
        proof["status"] != "validated"
        or _digest(inputs) != proof["input_sha256"]
        or _digest(program) != proof["program_content_sha256"]
        or sha256(program_files["program.json"]).hexdigest()
        != proof["program_sha256"]
    ):
        raise ValueError(
            "The run must contain its original validated program and matching digest."
        )
    provenance = None
    if any((run / row["directory"]).is_dir() for row in proof["attempts"]):
        provenance = verify(run, program_files)
    validate_program(
        program,
        inputs["bindings"],
        quantities=inputs["quantities"],
        topology=inputs["topology"],
    )
    hull = Hull.from_file(source)
    if (
        inputs["topology"].get("sha256")
        and inputs["topology"]["sha256"] != hull.metadata["native_sha256"]
    ):
        raise ValueError("The reference geometry differs from the model run.")
    rows, members, plans, piping, openings = compile_block(
        hull, program, inputs["bindings"], quantities=inputs["quantities"]
    )
    print(
        f"Compiled {len(rows)} native pieces in {perf_counter() - begin:.1f}s.",
        flush=True,
    )
    full = part(
        "KCS_parent_surface",
        "surface",
        hull.shape,
        "hull",
        "source",
        material="moulded shell surface",
    )
    ids = [r["id"].casefold() for r in [*rows, full]]
    if len(ids) != len(set(ids)):
        raise ValueError("Piece marks collide on this file system.")
    audit = audit_assembly(
        hull.shape,
        members,
        plans,
        piping,
        expected_stations_m=drawing_stations(inputs["bindings"]),
    )
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "geometry-audit.json", audit)
    if not audit["passed"]:
        print(
            "FAILED CHECKS",
            [k for k, v in audit["checks"].items() if not v["passed"]],
            flush=True,
        )
    for r in [*rows, full]:
        dest = out / "parts" / r["id"] / "part.step"
        dest.parent.mkdir(parents=True, exist_ok=True)
        export_piece(dest, r)
    colored_step(out / "block-assembly.step", rows)
    colored_step(out / "general-arrangement.step", [full, *rows[1:]])
    colored_step(
        out / "pipe-gallery.step",
        [p for p in rows if p["group"] in ("piping", "outfit")],
    )
    plate_rows = []
    for m in members:
        plane = "YZ" if m["kind"] in ("frame", "bulkhead") else "XY"
        path = out / "drawings" / (m["id"] + ".dxf")
        export_plate_dxf(m["shape"], path, plane)
        if m["kind"] == "frame":
            shell_section_template(
                hull, m["station_m"], out / "templates" / (m["id"] + ".dxf")
            )
        plate_rows.append(
            dict(
                mark=m["id"],
                kind=m["kind"],
                operation=m["operation"],
                thickness_mm=1000 * m["thickness_m"],
                station_m=m.get("station_m", ""),
                level_m=m.get("level_m", ""),
                drawing=str(path.relative_to(out)),
            )
        )
    table(out / "plate-register.csv", plate_rows)
    table(
        out / "parts.csv",
        [
            {
                **{k: v for k, v in r.items() if k != "shape"},
                "brep_faces": len(r["shape"].Faces()),
                "solid_volume_m3": r["shape"].Volume() / 1e9
                if r["shape"].Solids()
                else "",
            }
            for r in rows
        ],
    )
    table(out / "penetrations.csv", openings)
    table(
        out / "spools.csv",
        [
            {
                **i,
                "system": p["system"],
                "straight_cut_length_m": math.dist(i["a_m"], i["b_m"])
                if i["kind"] == "straight"
                else "",
            }
            for p in plans
            for i in p["items"]
        ],
    )
    table(
        out / "ports.csv",
        [dict(i, system=p["system"]) for p in plans for i in p["ports"]],
    )
    dump(out / "pipe-networks.json", plans)
    dump(out / "source.json", {**hull.metadata, "cuts": hull.cut_evidence})
    design = design_for_views("KCS 集装箱船 · 首肩部分段", rows)
    dump(out / "view-design.json", design)
    if views:
        from engineering_views import build_views

        build_views(design, out / "parts", out / "views")
    summary = {
        "native_piece_count": len(rows),
        "structural_plates_and_members": len(members),
        "systems": [p["system"] for p in plans],
        "openings": len(openings),
        "checked": len(audit["checks"]),
        "geometry_accepted": audit["passed"],
        "generation_model": proof["model"],
        "program_sha256": proof["program_sha256"],
        "elapsed_s": perf_counter() - begin,
    }
    dump(out / "build.json", summary)
    for name, data in program_files.items():
        (out / name).write_bytes(data)
    if provenance is not None:
        dump(out / "ai-provenance.json", provenance)
    print(json.dumps(summary), flush=True)
    return audit["passed"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--no-views", action="store_true")
    args = cli.parse_args()
    raise SystemExit(
        0 if build(args.source, args.run, args.out, not args.no_views) else 1
    )
