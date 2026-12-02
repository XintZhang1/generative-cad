"""Score one blind continuation at each of three internal KCS ship-ir prefixes."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import dist, isclose, pi
from pathlib import Path
from time import perf_counter

import cadquery as cq

from deepseek_api import DeepSeek, EFFORT, FAMILY, MODEL
from design_context import model_context
from history import DesignError
from naval_acceptance import plate_thickness
from naval_build import compile_block
from naval_piping import PIPE
from naval_program import (
    ARITY,
    OPERATIONS,
    SCHEMA,
    STAGES,
    _RecordedDeepSeek,
    _digest,
    _fields,
    _save,
    _topology_view,
    _validate,
)
from naval_project import check_drawing, drawing_source, resolve_ops
from scene_brief import prepare_brief


CUTS = (("DETAIL", 3), ("PRODUCTION", 1), ("OUTFIT", 1))
COMPLETION_BUDGET = 4096
STAGE_OPS = {
    "GA": ("INTERSECT_STATION", "INTERSECT_WATERLINE", "ROUTE_PIPE"),
    "DETAIL": (
        "FRAME_FROM_SECTION",
        "BULKHEAD_FROM_SECTION",
        "DECK_FROM_WATERLINE",
        "LONGITUDINAL_ON_SHELL",
    ),
    "PRODUCTION": ("ROUTE_PIPE", "SPOOL", "PASSAGE"),
    "OUTFIT": ("OUTFIT_FITTING",),
}
INSTRUCTION = """Continue an editable civilian ship CAD program by ONE operation in the active stage only. You receive the executed prefix, current observations and the drawing requirements. Several orders may meet the drawing. Select a useful remaining operation. Return one JSON object: {"relations":{},"operation":{"id":"new_feature_id","op":"current_stage_operation","args":{}}}. Add a typed symbolic relation only if this operation needs one. Reference earlier features with @ and dimensions with $ or -$. Use no literal dimensions. When the active stage already meets its complete drawing release, return only {"stage_end":true}. The caller checks the drawing before handing stage advancement to the user."""


def relation_dependencies(definitions, operations):
    used = {}

    def include(name):
        if name in definitions and name not in used:
            expr = definitions[name]
            used[name] = deepcopy(expr)
            for operand in expr[1:]:
                include(operand.removeprefix("$"))

    def scan(arg):
        if isinstance(arg, list):
            for value in arg:
                scan(value)
        elif isinstance(arg, str) and arg.startswith(("$", "-$")):
            include(arg.split("$", 1)[1])

    for row in operations:
        for arg in row["args"].values():
            scan(arg)
    return used


def visible_prefix(program, stage, count):
    index = STAGES.index(stage)
    stages = deepcopy(program["stages"][: index + 1])
    if not 0 < count < len(stages[-1]["ops"]):
        raise ValueError("Select a cut strictly inside the stage.")
    stages[-1]["ops"] = stages[-1]["ops"][:count]
    relations = relation_dependencies(
        program["relations"], (row for s in stages for row in s["ops"])
    )
    return {"schema": SCHEMA, "stages": stages, "relations": relations}


def semantic_operation(prefix, relations, row):
    """Resolve feature aliases and dimension-expression names, preserving independent drawing symbols."""
    refs = {"hull": ("source", "hull")}

    def dimension(name):
        if name not in relations:
            return ("binding", name)
        op, *names = relations[name]
        operands = [dimension(n.removeprefix("$")) for n in names]
        if op in ("sum", "product"):
            operands.sort(key=repr)
        return (op, *operands)

    def arg(value):
        if isinstance(value, list):
            return tuple(arg(v) for v in value)
        if value.startswith("@"):
            return refs[value[1:]]
        if value.startswith(("$", "-$")):
            result = dimension(value.split("$", 1)[1])
            return ("opposite", result) if value.startswith("-") else result
        return value

    def meaning(op):
        return op["op"], tuple((k, arg(v)) for k, v in sorted(op["args"].items()))

    for stage in prefix["stages"]:
        for op in stage["ops"]:
            refs[op["id"]] = meaning(op)
    return meaning(row)


def decision(prefix, reply, inputs, hull, cache):
    b, q = inputs["bindings"], inputs["quantities"]
    stage = prefix["stages"][-1]["id"]
    if (
        isinstance(reply, dict)
        and set(reply) == {"stage_end"}
        and reply["stage_end"] is True
    ):
        _validate(prefix, b, q, partial=True, topology=inputs["topology"])
        check_drawing(prefix, b, hull, cache, quantities=q)
        return (
            "program_complete" if stage == STAGES[-1] else "awaiting_user_confirmation",
            prefix,
        )
    _fields(reply, ("relations", "operation"), "Single-step completion")
    _fields(reply["operation"], ("id", "op", "args"), "Next operation")
    if reply["operation"]["op"] not in STAGE_OPS[stage]:
        raise DesignError(f"Operation is outside the active {stage} stage.")
    new_relations = reply["relations"]
    if not isinstance(new_relations, dict) or set(new_relations) & set(
        prefix["relations"]
    ):
        raise DesignError("Expected new dimension relations for this operation.")
    candidate = deepcopy(prefix)
    candidate["relations"].update(new_relations)
    candidate["stages"][-1]["ops"].append(reply["operation"])
    _validate(candidate, b, q, partial=True, topology=inputs["topology"])
    if (
        set(new_relations)
        - relation_dependencies(candidate["relations"], [reply["operation"]]).keys()
    ):
        raise DesignError(
            "Each new relation must contribute to the selected operation."
        )
    return "operation", candidate


def geometry(program, inputs, hull):
    """Construct the prefix through the same native block compiler used for delivery."""
    b, q = inputs["bindings"], inputs["quantities"]
    rows, members, plans, piping, openings = compile_block(
        hull, program, b, quantities=q
    )
    arguments = {name: a for _, name, _, a in resolve_ops(program, b, quantities=q)}
    completed = set()
    observations = []
    for member in members:
        kind = member["kind"]
        if kind == "frame":
            a = arguments[member["id"]]
            x = arguments[a["section"][1:]]["x"]
            station = next(
                (k for k in b if k.startswith("station_") and isclose(b[k], x)), None
            )
            thick = plate_thickness(member)
            if (
                station
                and isclose(a["width"], b["frame_depth"])
                and thick is not None
                and isclose(thick, b["frame_gauge"] * 1000, abs_tol=0.05)
            ):
                completed.add("frame at " + station)
            observations.append(
                {"feature": member["id"], "kind": kind, "web_thickness_mm": thick}
            )
        elif kind == "bulkhead":
            if isclose(member["station_m"], b["divider_station"]) and isclose(
                member["thickness_m"], b["divider_gauge"]
            ):
                completed.add("division at divider_station")
        elif kind == "deck":
            for level, gauge in (
                ("platform_top", "platform_gauge"),
                ("upper_deck_top", "upper_deck_gauge"),
            ):
                if isclose(member["level_m"], b[level]) and isclose(
                    member["thickness_m"], b[gauge]
                ):
                    completed.add("deck at " + level)
        elif kind == "longitudinal":
            a = arguments[member["operation"]]
            for level in ("lower_stringer_z", "upper_stringer_z"):
                if all(
                    isclose(a[k], b[d])
                    for k, d in (
                        ("z", level),
                        ("start_x", "block_aft"),
                        ("end_x", "block_fore"),
                        ("width", "stringer_width"),
                        ("thickness", "stringer_gauge"),
                    )
                ):
                    completed.add(a["side"] + " reinforcement at " + level)
    for line in plans:
        item = next(row for row in line["items"] if row["kind"] == "straight")
        straight = piping[item["id"]]
        od, wall = PIPE[item["dn"]]
        length = dist(item["a_m"], item["b_m"])
        expected = pi * (od * wall - wall**2) * length * 1e9
        middle = cq.Vector(*((a + b) * 500 for a, b in zip(item["a_m"], item["b_m"])))
        ratio = straight.Volume() / expected
        open_axis = not any(s.isInside(middle, 1e-5) for s in straight.Solids())
        if open_axis and isclose(ratio, 1.0, rel_tol=1e-4):
            completed.add("catalogue spool for " + line["system"])
        observations.append(
            {
                "system": line["system"],
                "straight": item["id"],
                "open_axis": open_axis,
                "metal_volume_ratio": ratio,
            }
        )
    for opening in openings:
        if isclose(opening["plane_x_m"], b["divider_station"]) and isclose(
            2 * opening["measured_radial_gap_mm"],
            b["diametral_clearance"] * 1000,
            abs_tol=0.11,
        ):
            completed.add("division passage for " + opening["system"])
    for row in rows:
        if row["kind"] != "inlet flange":
            continue
        a = arguments[row["operation"]]
        holes = max(
            len(f.innerWires()) for f in row["shape"].Faces() if f.geomType() == "PLANE"
        )
        if (
            a["kind"] == "flange"
            and a["end"] == "start"
            and holes == row["bolt_holes"] + 1
        ):
            completed.add("inlet flange for " + row["system"])
        observations.append(
            {
                "feature": row["id"],
                "system": row["system"],
                "native_inner_loops": holes,
                "catalogue_bolts": row["bolt_holes"],
            }
        )
    current = program["stages"][-1]["ops"][-1]
    witnesses = [r["shape"] for r in rows if r["operation"] == current["id"]]
    # The compiler materializes a route when its spool is made. Its own output is a wire.
    if current["op"] == "ROUTE_PIPE":
        a = arguments[current["id"]]
        witnesses = [
            cq.Wire.makePolygon(
                [cq.Vector(*(v * 1000 for v in p)) for p in a["points"]]
            )
        ]
    elif current["op"] == "INTERSECT_STATION":
        witnesses = [hull.section_at(arguments[current["id"]]["x"])]
    elif current["op"] == "INTERSECT_WATERLINE":
        witnesses = [
            hull.waterplane_in_block(
                arguments[current["id"]]["z"], (b["block_aft"], b["block_fore"])
            )
        ]
    return {
        "native_pieces_by_kind": dict(Counter(r["kind"] for r in rows)),
        "completed_drawing_requirements": sorted(completed),
        "observations": observations,
        "last_operation_geometry": {
            "valid": bool(witnesses) and all(s.isValid() for s in witnesses),
            "pieces": len(witnesses),
            "faces": sum(len(s.Faces()) for s in witnesses),
            "edges": sum(len(s.Edges()) for s in witnesses),
            "solid_volume_m3": sum(s.Volume() for s in witnesses if s.Solids()) / 1e9,
        },
    }


def prompt_for(prefix, inputs, measured, sections):
    b, q = inputs["bindings"], inputs["quantities"]
    stage = prefix["stages"][-1]["id"]
    _, brief = prepare_brief(
        {"context": inputs["brief"], "bindings": b, "quantities": q, "units": "m"}
    )
    return {
        "drawing": brief,
        "active_stage": stage,
        "stage_requirements": model_context(inputs["stage_hints"][stage]),
        "executed_prefix": prefix,
        "source_topology": _topology_view(inputs["topology"], b),
        "native_observations": {
            "closed_plane_sections": sum(s["closed"] for s in sections),
            "intersection_edge_counts": [s["actual_section_edges"] for s in sections],
            "native_pieces_by_kind": measured["native_pieces_by_kind"],
            "completed_drawing_requirements": measured[
                "completed_drawing_requirements"
            ],
        },
        "available_binding_types": q,
        "relation_operators": ARITY,
        "allowed_operations": {
            op: {"returns": OPERATIONS[op][0], "args": OPERATIONS[op][1]}
            for op in STAGE_OPS[stage]
        },
    }


def original_reply(folder, provider, payload):
    """Reuse exactly this recorded first answer when re-running local measurements."""
    if (folder / "response.txt").is_file():
        request = json.loads((folder / "request.json").read_bytes())
        receipt = json.loads((folder / "receipt.json").read_bytes())
        messages = request.pop("messages", None)
        if (
            request
            != {
                "model": MODEL,
                "thinking": {"type": "enabled"},
                "reasoning_effort": EFFORT["assist"],
                "response_format": {"type": "json_object"},
                "max_tokens": COMPLETION_BUDGET,
            }
            or receipt["provider_model"] != MODEL
            or receipt["finish_reason"] != "stop"
            or not receipt.get("response_id")
            or not isinstance(messages, list)
            or len(messages) != 2
            or messages[0] != {"role": "system", "content": INSTRUCTION}
            or not isinstance(messages[1], dict)
            or set(messages[1]) != {"role", "content"}
            or messages[1]["role"] != "user"
            or _digest(json.loads(messages[1]["content"])) != _digest(payload)
            or any(
                receipt[key] != sha256((folder / name).read_bytes()).hexdigest()
                for key, name in (
                    ("request_sha256", "request.json"),
                    ("response_sha256", "response.txt"),
                )
            )
        ):
            raise ValueError(
                "Existing provider evidence differs from this prefix request."
            )
        return json.loads((folder / "response.txt").read_bytes())
    provider.folder = folder
    start = perf_counter()
    try:
        return provider.generate("assist", INSTRUCTION, payload)
    finally:
        _save(folder / "provider-time.json", {"elapsed_s": perf_counter() - start})


def run(hull_path, archive, out, provider):
    archive, out = Path(archive), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((archive / "local_input.json").read_bytes())
    program = json.loads((archive / "program.json").read_bytes())
    proof = json.loads((archive / "result.json").read_bytes())
    hull, topology, _ = drawing_source(hull_path)
    if (
        proof["status"] != "validated"
        or _digest(inputs) != proof["input_sha256"]
        or _digest(program) != proof["program_content_sha256"]
        or topology["sha256"] != inputs["topology"]["sha256"]
    ):
        raise ValueError("KCS source or archived design identity mismatch.")
    cache = {}
    ga = {
        "schema": SCHEMA,
        "relations": relation_dependencies(
            program["relations"], program["stages"][0]["ops"]
        ),
        "stages": program["stages"][:1],
    }
    sections = check_drawing(
        ga, inputs["bindings"], hull, cache, quantities=inputs["quantities"]
    )["source_sections"]
    results = []
    for stage, count in CUTS:
        start = perf_counter()
        folder = out / f"{stage.lower()}-after-{count}"
        folder.mkdir(exist_ok=True)
        prefix = visible_prefix(program, stage, count)
        _validate(
            prefix,
            inputs["bindings"],
            inputs["quantities"],
            partial=True,
            topology=inputs["topology"],
        )
        before = geometry(prefix, inputs, hull)
        _save(folder / "prefix-geometry.json", before)
        payload = prompt_for(prefix, inputs, before, sections)
        result = {
            "stage": stage,
            "operations_in_stage_prefix": count,
            "executed_operations": sum(len(s["ops"]) for s in prefix["stages"]),
            "prefix_sha256": _digest(prefix),
            "prefix_replay_s": perf_counter() - start,
            "syntax_valid": False,
            "native_executable": False,
            "advances_drawing": False,
            "same_reference_next_operation": False,
        }
        print(
            f"{stage} after {count}: measured prefix, requesting one continuation.",
            flush=True,
        )
        try:
            reply = original_reply(folder, provider, payload)
            state, candidate = decision(prefix, reply, inputs, hull, cache)
            result.update(decision=state, syntax_valid=True)
            if state == "operation":
                # The held-out operation is opened for scoring only after the provider answer exists.
                reference = program["stages"][STAGES.index(stage)]["ops"][count]
                result["prediction"] = reply
                result["reference_next_operation"] = reference
                result["same_reference_next_operation"] = semantic_operation(
                    prefix, candidate["relations"], reply["operation"]
                ) == semantic_operation(prefix, program["relations"], reference)
                check_start = perf_counter()
                after = geometry(candidate, inputs, hull)
                result["candidate_replay_s"] = perf_counter() - check_start
                _save(folder / "candidate-geometry.json", after)
                result["native_executable"] = after["last_operation_geometry"]["valid"]
                old, new = (
                    set(s["completed_drawing_requirements"]) for s in (before, after)
                )
                result["newly_satisfied"] = sorted(new - old)
                result["lost_requirements"] = sorted(old - new)
                result["advances_drawing"] = result["native_executable"] and old < new
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        if (folder / "provider-time.json").is_file():
            result["provider_s"] = json.loads(
                (folder / "provider-time.json").read_bytes()
            )["elapsed_s"]
        if (folder / "receipt.json").is_file():
            result["receipt"] = json.loads((folder / "receipt.json").read_bytes())
        result["elapsed_s"] = perf_counter() - start
        result["evidence_directory"] = folder.name
        _save(folder / "score.json", result)
        results.append(result)
        print(
            stage,
            {
                k: result[k]
                for k in (
                    "native_executable",
                    "advances_drawing",
                    "same_reference_next_operation",
                )
            },
            result.get("error", ""),
            flush=True,
        )
    report = {
        "model": FAMILY,
        "schema": SCHEMA,
        "source_sha256": topology["sha256"],
        "reference_program_sha256": _digest(program),
        "scope": "Three preselected internal prefixes of one KCS design. One first reply per prefix. Stage stopping and cross-project generalization were not measured.",
        "selection": "Three transverse frames, one pipe spool and one inlet flange already committed, respectively.",
        "metrics": {
            k: sum(r[k] for r in results)
            for k in (
                "syntax_valid",
                "native_executable",
                "advances_drawing",
                "same_reference_next_operation",
            )
        },
        "cases": results,
    }
    _save(out / "result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hull", type=Path)
    parser.add_argument("reference_run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--provider-root", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()
    run(
        args.hull,
        args.reference_run,
        args.out,
        _RecordedDeepSeek(
            completion_budget=COMPLETION_BUDGET,
            transport=DeepSeek(
                root=args.provider_root, completion_budget=COMPLETION_BUDGET
            ).request,
        ),
    )
