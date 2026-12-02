"""Evaluate local workflow predictions against native KCS, NAPA, and mounting-fixture geometry."""

import argparse
from copy import deepcopy
from functools import lru_cache
import json
from math import isfinite, pi
from pathlib import Path
import random
from time import perf_counter

from local_topology import MM_PER_M, TOPOLOGICAL_MM
from naval_acceptance import actual_cylinder, metal_at
from naval_build import crossing
from naval_hull import Hull
from naval_piping import PIPE
from naval_project import pipe_plan, resolve_ops
from naval_structure import bulkhead_from_section, cut_passage


ROOT = Path(__file__).resolve().parent
HOST = "S3"
ALLOWANCE = "S5"
ROUTES = {"ballast": ("S1", "S4"), "service_water": ("S0", "S2")}
FINISH = ["OP.FINISH"]


def terminated_action(predict_batch, context):
    (proposal,) = predict_batch([context])
    if proposal["ended"] is not True:
        raise ValueError(f"Decoder reached its action budget without END: {proposal['tokens']}")
    return proposal["tokens"]


def inference_metadata(engine, *, sampled, typed_beam):
    import torch

    quantized = [
        layer for layer in engine.model.modules()
        if isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
    ]
    packed_weights = sum(layer.weight().numel() for layer in quantized)
    packed_biases = sum(layer.bias().numel() for layer in quantized if layer.bias() is not None)
    registered = sum(param.numel() for param in engine.model.parameters())
    total = registered + packed_weights + packed_biases
    precision = "dynamic_qint8" if quantized else "float32"
    if engine.device.type == "cuda":
        precision = "autocast_bfloat16" if torch.cuda.is_bf16_supported() else "autocast_float16"
    modes = ["greedy"]
    if sampled:
        modes.append("seeded sampling")
    if typed_beam:
        modes.append("typed beam")
    return {
        "inference": f"{engine.device} {precision}, {', '.join(modes)}",
        "quantization": "CPU dynamic int8 Linear" if quantized else "none",
        "parameters": total,
        "architecture_parameters": total,
        "retained_float_parameters": registered + packed_biases,
        "registered_float_parameters": registered,
        "packed_qint8_weight_parameters": packed_weights,
        "packed_float_bias_parameters": packed_biases,
        "quantized_projections": len(quantized),
        "context": engine.context,
        "cpu_threads": torch.get_num_threads(),
        "greedy_requires_decoder_end": True,
    }


class PassageSection:
    def inspect(self, station):
        plate = self.plate(station)
        rows = []
        for role, (ref, od) in self.route_symbols.items():
            _, centre = crossing(self.lines[role], station)
            has_metal = metal_at(plate, [c * MM_PER_M for c in centre])
            rows.append(
                dict(
                    role=role, ref=ref, od=od, crosses=[self.host] if has_metal else []
                )
            )
        return rows

    def dimensions(self, station, edits):
        symbols = {self.allowance_symbol: self.clearance}
        for role, (_, od) in self.route_symbols.items():
            segment, _ = crossing(self.lines[role], station)
            symbols[od] = edits.get(role, PIPE[segment["dn"]][0])
        return symbols

    def construct(self, steps, station, edits):
        """Interpret predicted references, allowing a well-typed but incorrect design."""
        refs = {ref: role for role, (ref, _) in self.route_symbols.items()}
        symbols = self.dimensions(station, edits)
        location = diameter = None
        solid = self.plate(station)
        complete = False
        for step in steps:
            match step:
                case ["OP.locate_crossing", route, host] if location is None:
                    if host != self.host or route not in refs:
                        raise ValueError("Unbound route or transverse host")
                    segment, centre = crossing(self.lines[refs[route]], station)
                    location = (route, host, centre, segment["axis_a"])
                case ["OP.derive_bore", "REL.sum", a, b] if diameter is None:
                    if a not in symbols or b not in symbols:
                        raise ValueError("Bore expression requires two length symbols")
                    diameter = symbols[a] + symbols[b]
                case ["OP.cut_passage", host, route] if not complete:
                    if (
                        location is None
                        or diameter is None
                        or (route, host) != location[:2]
                    ):
                        raise ValueError(
                            "Passage requires its own crossing and a bore expression"
                        )
                    solid = cut_passage(solid, location[2], location[3], diameter)
                    complete = True
                case _:
                    raise ValueError("Unknown, duplicated, or unsupported CAD action")
        return solid, complete

    def measure(self, solid, requested, station, edits):
        _, center = crossing(self.lines[requested], station)
        center_mm = [v * MM_PER_M for v in center]
        other = next(r for r in self.route_symbols if r != requested)
        _, other_center = crossing(self.lines[other], station)
        od = self.dimensions(station, edits)[self.route_symbols[requested][1]]
        desired = (od + self.clearance) * MM_PER_M
        measured = actual_cylinder(solid, center_mm, desired / 2)
        gauge = self.bindings["divider_gauge"] * MM_PER_M
        expected_volume = pi * (desired / 2) ** 2 * gauge
        # Measure the small removed solid directly. Subtracting two hull-sized
        # quadratures loses accuracy at the scale of the cylindrical cutout.
        removed = self.plate(station).cut(solid).Volume()
        checks = dict(
            valid_single_solid=bool(solid.isValid() and len(solid.Solids()) == 1),
            cylinder_diameter=bool(
                measured and abs(2 * measured[1] - desired) <= TOPOLOGICAL_MM
            ),
            cylinder_axis=bool(measured and measured[2] <= TOPOLOGICAL_MM),
            through_plate=bool(measured and abs(measured[3] - gauge) <= TOPOLOGICAL_MM),
            open_at_requested_route=not metal_at(solid, center_mm),
            other_route_still_solid=metal_at(
                solid, [v * MM_PER_M for v in other_center]
            ),
            removed_volume=abs(removed - expected_volume)
            <= pi * desired * TOPOLOGICAL_MM * gauge,
        )
        return dict(
            passed=all(checks.values()),
            checks=checks,
            station_m=station,
            expected_center_m=center,
            requested_od_m=od,
            measured_bore_mm=2 * measured[1] if measured else None,
            removed_volume_mm3=removed,
        )


class KCSSection(PassageSection):
    route_symbols = ROUTES
    host, host_role, allowance_symbol = HOST, "divider", ALLOWANCE

    def __init__(self, root):
        source = root / "data" / "ship-kcs" / "KCS_hull_SVA.igs"
        self.hull = Hull.from_file(source)
        archive = root / "examples" / "kcs_shoulder_run"
        inputs = json.loads((archive / "local_input.json").read_bytes())
        self.bindings = inputs["bindings"]
        source_program = json.loads((archive / "program.json").read_bytes())
        route_ops = [
            op
            for stage in source_program["stages"]
            for op in stage["ops"]
            if op["op"] == "ROUTE_PIPE"
        ]
        geometry_prefix = {
            "relations": {},
            "stages": [{"id": "GA", "ops": route_ops}],
        }
        rows = resolve_ops(
            geometry_prefix, self.bindings, quantities=inputs["quantities"]
        )
        self.lines = {a["system"]: pipe_plan(a, self.bindings) for _, _, _, a in rows}
        self.station = self.bindings["divider_station"]
        self.clearance = self.bindings["diametral_clearance"]
        self._plates = {}

    def plate(self, station):
        if station not in self._plates:
            b = self.bindings
            self._plates[station] = bulkhead_from_section(
                self.hull.section_at(station),
                b["divider_gauge"],
                block_x=(b["block_aft"], b["block_fore"]),
            )
        return self._plates[station]


class NAPAWeb(PassageSection):
    """One actual transverse deck-beam web; two new design-fixture routes are imposed."""

    route_symbols = {"service_water": ("S8", "S0"), "ballast": ("S2", "S6")}
    host, host_role, allowance_symbol = "S5", "frame", "S1"

    def __init__(self, root):
        from hashlib import file_digest, sha256
        from itertools import groupby
        from xml.etree import ElementTree as ET
        from zipfile import ZipFile
        import cadquery as cq
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.Geom import Geom_BSplineCurve
        from OCP.TColgp import TColgp_Array1OfPnt
        from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
        from OCP.gp import gp_Pnt

        folder = root / "data" / "ship-kcs"
        manifest_bytes = (folder / "NAPA-OHCM.source.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        archive = folder / "NAPA-OHCM_MID-SHIP-V286.zip"
        with archive.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
                raise ValueError("NAPA OCX bytes differ from the source manifest")
        self.input_hashes = {archive.name: manifest["sha256"], "NAPA-OHCM.source.json": sha256(manifest_bytes).hexdigest()}
        with ZipFile(archive) as z:
            doc = ET.fromstring(z.read("NAPA-OHCM_MID-SHIP-V286.3docx"))
        member = "P:P1/MDKBEAM#12"
        plate = doc.find(f".//{{*}}Plate[@name='{member}']")
        curve = plate.find("./{*}OuterContour/{*}NURBS3D")
        properties = curve.find("{*}NURBSproperties")
        points = curve.findall("./{*}ControlPtList/{*}ControlPoint")
        if properties.get("isRational") != "false" or any(
            float(p.get("weight")) != 1 for p in points
        ):
            raise ValueError("Expected the polynomial deck-beam web contour")

        def metres(element):
            if element.get("unit") != "Um":
                raise ValueError("Expected OCX coordinates and thickness in metres")
            return float(element.get("numericvalue"))

        poles = TColgp_Array1OfPnt(1, len(points))
        xyz = []
        for index, point in enumerate(points, 1):
            coords = [metres(point.find("./{*}Point3D/{*}" + ax)) for ax in "XYZ"]
            xyz.append(coords)
            poles.SetValue(index, gp_Pnt(*(v * MM_PER_M for v in coords)))
        self.station = xyz[0][0]
        if max(abs(p[0] - self.station) for p in xyz) > TOPOLOGICAL_MM / MM_PER_M:
            raise ValueError("The selected web is not transverse")
        knots = list(map(float, curve.find("{*}KnotVector").get("value").split()))
        knot_groups = [(k, len(list(group))) for k, group in groupby(knots)]
        values = TColStd_Array1OfReal(1, len(knot_groups))
        mults = TColStd_Array1OfInteger(1, len(knot_groups))
        for i, (k, n) in enumerate(knot_groups, 1):
            values.SetValue(i, k)
            mults.SetValue(i, n)
        spine = Geom_BSplineCurve(
            poles, values, mults, int(properties.get("degree")), False
        )
        # Keep the native NURBS spans. Its repeated interior knots mark sharp
        # changes in tangent, which need explicit vertices on this plate outline.
        wire = cq.Wire.assembleEdges(
            [
                cq.Edge(BRepBuilderAPI_MakeEdge(spine, a[0], b[0]).Edge())
                for a, b in zip(knot_groups, knot_groups[1:])
            ]
        )
        gauge = metres(plate.find("./{*}PlateMaterial/{*}Thickness"))
        self.bindings = {"divider_gauge": gauge}
        self.web = bulkhead_from_section(wire, gauge)
        centre = self.web.Center()
        self.clearance = 0.025
        self.lines = {}
        for role, offset, dn in [
            ("ballast", 1.0, "DN100"),
            ("service_water", -1.0, "DN80"),
        ]:
            y, z = centre.y / MM_PER_M + offset, centre.z / MM_PER_M
            segment = dict(
                kind="straight",
                dn=dn,
                axis_a=[1, 0, 0],
                a_m=[self.station - 1.0, y, z],
                b_m=[self.station + 1.0, y, z],
            )
            self.lines[role] = dict(system=role, items=[segment])
        material = plate.find("./{*}PlateMaterial").get("localRef")
        density_node = doc.find(f".//{{*}}Material[@id='{material}']/{{*}}Density")
        if density_node.get("unit") != "UKgOverm3":
            raise ValueError("Expected SI density for the source plate")
        dry_mass = float(
            plate.find("./{*}PhysicalProperties/{*}DryWeight").get("numericvalue")
        )
        volume_m3 = self.web.Volume() / MM_PER_M**3
        predicted_mass = volume_m3 * float(density_node.get("numericvalue"))
        self.metadata = dict(
            source=manifest["source_page"],
            archive_sha256=manifest["sha256"],
            ocx_plate=member,
            plate_id=plate.get("id"),
            degree=int(properties.get("degree")),
            poles=len(points),
            gauge_m=gauge,
            source_dry_mass_kg=dry_mass,
            volume_m3=volume_m3,
            computed_mass_kg=predicted_mass,
            mass_relative_error=abs(predicted_mass / dry_mass - 1),
            scope="Independent NAPA OCX web outer NURBS and source gauge only. Routes, fittings allowance and requested operations are hypothetical. Bare web study excludes stiffeners and local structural checks; 'frame' denotes its transverse web role in the decoder.",
        )

    def plate(self, station):
        return self.web.translate(((station - self.station) * MM_PER_M, 0.0, 0.0))


def committed(scene, route, depth):
    ref, od = scene.route_symbols[route]
    return [
        ["OP.locate_crossing", ref, scene.host],
        ["OP.derive_bore", "REL.sum", od, scene.allowance_symbol],
        ["OP.cut_passage", scene.host, ref],
    ][:depth]


PUBLIC_KCS_FAMILY = "public:kcs:forward-shoulder"


@lru_cache(maxsize=2)
def _frozen_public_kcs(root):
    from hashlib import file_digest
    from naval_hull import SVA_SHA256
    from workflow_corpus import penetration_context

    expected = {
        "data/ship-kcs/KCS_hull_SVA.igs": SVA_SHA256,
        "examples/kcs_shoulder_run/local_input.json": "cd0907d64db6c41fe8f41544d5dacbd4159511d1459d77f22deef6d84bae647f",
        "examples/kcs_shoulder_run/program.json": "3fddd256718780c20960bb9240247d6228bc331bc0dff03bc55a4324985c1ebc",
    }
    for name, digest in expected.items():
        with (root / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Public KCS fixture identity mismatch: {name}")
    scene = KCSSection(root)
    scene.input_hashes = expected.copy()
    routes = scene.inspect(scene.station)
    states = {}
    for role in scene.route_symbols:
        for depth in range(4):
            steps = committed(scene, role, depth)
            ctx = penetration_context(
                routes=routes,
                hosts=[dict(role=scene.host_role, ref=scene.host)],
                requested_route=role,
                requested_host=scene.host_role,
                history=steps,
                allowance=scene.allowance_symbol,
            )
            states[tuple(ctx)] = role, depth
    return scene, states


def public_kcs_rows(root=ROOT):
    """Visible symbolic state only; no labels, metric bindings, filenames, or future operations."""
    _, states = _frozen_public_kcs(Path(root).resolve())
    return [
        dict(
            family=PUBLIC_KCS_FAMILY,
            domain="penetration",
            split="test",
            context=list(ctx),
        )
        for ctx in states
    ]


def match_public_kcs(episode, root=ROOT):
    if (episode.get("family"), episode.get("domain"), episode.get("split")) != (
        PUBLIC_KCS_FAMILY,
        "penetration",
        "test",
    ):
        return None
    return next(
        (
            row
            for row in public_kcs_rows(root)
            if row["context"] == episode.get("context")
        ),
        None,
    )


def verify_public_action(episode, action, root=ROOT):
    """Verify one proposed step; a temporary witness cut evaluates a bore relation in isolation."""
    method = "public_kcs_occt_and_symbolic_rebindings"
    row = match_public_kcs(episode, root)
    if row is None:
        return dict(status="unverified", method="unregistered_public_prefix")
    if (
        not isinstance(action, list)
        or not action
        or not all(isinstance(t, str) for t in action)
    ):
        return dict(status="fail", method=method, reason="Malformed action")
    scene, states = _frozen_public_kcs(Path(root).resolve())
    role, depth = states[tuple(row["context"])]
    steps = committed(scene, role, depth)
    if action != FINISH:
        steps.append(action)
    checks = {}
    try:
        for edit, station, edits in interventions_for(scene, role):
            shape, complete = scene.construct(steps, station, edits)
            segment, centre = crossing(scene.lines[role], station)
            if action == FINISH or action[0] == "OP.cut_passage":
                passed = (
                    complete and scene.measure(shape, role, station, edits)["passed"]
                )
            elif action[0] == "OP.locate_crossing":
                passed = action[1] == scene.route_symbols[role][0] and metal_at(
                    shape, [c * MM_PER_M for c in centre]
                )
            elif action[0] == "OP.derive_bore":
                bank = scene.dimensions(station, edits)
                witness = cut_passage(
                    scene.plate(station),
                    centre,
                    segment["axis_a"],
                    bank[action[2]] + bank[action[3]],
                )
                passed = scene.measure(witness, role, station, edits)["passed"]
            else:
                return dict(status="unverified", method=method)
            checks[edit] = bool(passed)
    except (ValueError, RuntimeError) as exc:
        return dict(status="fail", method=method, reason=str(exc))
    return dict(
        status="pass" if all(checks.values()) else "fail",
        method=method,
        intervention_checks=checks,
    )


def interventions_for(scene, role):
    other = next(r for r in scene.route_symbols if r != role)
    return [
        ("original", scene.station, {}),
        ("change_selected_straight_od", scene.station, {role: 0.105}),
        ("change_other_straight_od", scene.station, {other: 0.098}),
        ("move_division", scene.station + 0.16, {}),
        ("change_both_od_independently", scene.station, {role: 0.101, other: 0.106}),
    ]


def pool_trials(scene, sample_batch, budget, seed, temperature):
    """Sample whole trajectories; no corrective actions or reference sequence in the sampler."""
    from workflow_corpus import penetration_context
    from workflow_relations import batch_bores

    if budget < 1 or temperature <= 0:
        raise ValueError(
            "Pass-at-k needs at least one sampled trajectory and positive temperature"
        )
    routes = scene.inspect(scene.station)
    tasks = []
    for task_no, role in enumerate(scene.route_symbols):
        start = perf_counter()
        draws = [
            dict(actions=[], terminal=None, nominal=False, rebound=False)
            for _ in range(budget)
        ]
        for turn in range(5):
            active = [d for d in draws if d["terminal"] is None]
            if not active:
                break
            prompts = [
                penetration_context(
                    routes=routes,
                    hosts=[dict(role=scene.host_role, ref=scene.host)],
                    requested_route=role,
                    requested_host=scene.host_role,
                    allowance=scene.allowance_symbol,
                    history=d["actions"],
                )
                for d in active
            ]
            predictions = sample_batch(
                prompts, temperature=temperature, seed=seed + 5 * task_no + turn
            )
            if len(predictions) != len(active):
                raise ValueError("One model reply per trajectory is required")
            for d, packet in zip(active, predictions):
                action = list(packet["tokens"])
                d["actions"].append(action)
                if not packet["ended"]:
                    d["terminal"] = "Unterminated action"
                    continue
                if action == FINISH:
                    d["terminal"] = "finish"
                    continue
                try:
                    scene.construct(d["actions"], scene.station, {})
                except (ValueError, RuntimeError) as exc:
                    d["terminal"] = str(exc)
        variants = interventions_for(scene, role)
        banks = [scene.dimensions(x, edits) for _, x, edits in variants]
        bindings = {symbol: [entry[symbol] for entry in banks] for symbol in banks[0]}
        relations = [
            next((a for a in d["actions"] if a[:1] == ["OP.derive_bore"]), [])
            for d in draws
        ]
        valid, values = batch_bores(
            relations, bindings, {k: "length" for k in bindings}
        )
        for i, d in enumerate(draws):
            if d["terminal"] is None:
                d["terminal"] = "Action budget exhausted"
            if d["terminal"] != "finish" or not valid[i]:
                continue
            measurements = {}
            for j, (edit, x, edits) in enumerate(variants):
                shape, has_cut = scene.construct(d["actions"][:-1], x, edits)
                if not has_cut:
                    break
                m = scene.measure(shape, role, x, edits)
                native_bore = m["measured_bore_mm"]
                measurements[edit] = dict(
                    passed=m["passed"],
                    bore_mm=native_bore,
                    predicted_relation_mm=float(values[i, j]) * MM_PER_M,
                )
                if j == 0:
                    d["nominal"] = m["passed"]
                    if not d["nominal"]:
                        break
            d["measurements"] = measurements
            d["rebound"] = len(measurements) == len(variants) and all(
                m["passed"] for m in measurements.values()
            )
        chosen = next((i for i, d in enumerate(draws) if d["nominal"]), None)
        unique = len({tuple(tuple(a) for a in d["actions"]) for d in draws})
        tasks.append(
            dict(
                requested=role,
                budget=budget,
                distinct_trajectories=unique,
                elapsed_s=perf_counter() - start,
                chosen_first_nominal=chosen,
                chosen_passed_rebindings=chosen is not None
                and draws[chosen]["rebound"],
                any_passed_rebindings=any(d["rebound"] for d in draws),
                draws=draws,
            )
        )
    return dict(
        seed=seed,
        temperature=temperature,
        budget_per_task=budget,
        tasks=tasks,
        selection="First sample passing nominal kernel/intent checks. Hidden rebindings score that choice and the best of the set retrospectively.",
        selected_and_rebound=sum(t["chosen_passed_rebindings"] for t in tasks),
        pass_at_k=sum(t["any_passed_rebindings"] for t in tasks),
    )


def structural_candidates(history, routes, allowance):
    """Bind only by quantity/shape type and data dependency, independently of the requested service."""
    ops = {a[0]: a for a in history}
    candidates = [FINISH]
    if "OP.cut_passage" in ops:
        return candidates
    if "OP.locate_crossing" not in ops:
        for r in routes:
            for host in r["crosses"]:
                candidates.append(["OP.locate_crossing", r["ref"], host])
    if "OP.derive_bore" not in ops:
        lengths = [r["od"] for r in routes] + [allowance]
        candidates.extend(
            ["OP.derive_bore", "REL.sum", a, b] for a in lengths for b in lengths
        )
    if "OP.locate_crossing" in ops and "OP.derive_bore" in ops:
        _, route, host = ops["OP.locate_crossing"]
        candidates.append(["OP.cut_passage", host, route])
    return candidates


def typed_trials(scene, score_actions, width, measurement_cache=None):
    from workflow_corpus import penetration_context

    if width < 1:
        raise ValueError("At least one beam is required")
    tasks = []
    routes = scene.inspect(scene.station)
    if measurement_cache is None:
        measurement_cache = {}
    for role in scene.route_symbols:
        start = perf_counter()
        calls = scored = early_stops = 0
        finished = []
        first = []
        beams = [([], 0.0)]
        for depth in range(4):
            next_beams = []
            for history, score in beams:
                prompt = penetration_context(
                    routes=routes,
                    hosts=[dict(role=scene.host_role, ref=scene.host)],
                    requested_route=role,
                    requested_host=scene.host_role,
                    allowance=scene.allowance_symbol,
                    history=history,
                )
                actions = structural_candidates(history, routes, scene.allowance_symbol)
                outputs = [float(v) for v in score_actions(prompt, actions)]
                if len(outputs) != len(actions) or not all(
                    isfinite(v) for v in outputs
                ):
                    raise ValueError(
                        "Scorer must return one finite log score per candidate"
                    )
                calls += 1
                scored += len(actions)
                ranked = sorted(zip(actions, outputs), key=lambda pair: -pair[1])
                if depth == 0:
                    first = [dict(action=a, score=s) for a, s in ranked]
                for action, value in ranked:
                    path = [*history, action]
                    accumulated = score + value
                    if action == FINISH:
                        if any(a[0] == "OP.cut_passage" for a in history):
                            finished.append((path, accumulated))
                        else:
                            early_stops += 1
                    else:
                        next_beams.append((path, accumulated))
            beams = sorted(next_beams, key=lambda beam: -beam[1])[:width]
        proposals = []
        chosen = None
        for path, score in sorted(finished, key=lambda beam: -beam[1])[:width]:
            measurements = {}
            for variant, x, edits in interventions_for(scene, role):
                key = (role, tuple(map(tuple, path)), variant)
                if key not in measurement_cache:
                    body, _ = scene.construct(path[:-1], x, edits)
                    measurement_cache[key] = scene.measure(body, role, x, edits)[
                        "passed"
                    ]
                measurements[variant] = measurement_cache[key]
                if variant == "original" and not measurements[variant]:
                    break
            nominal = measurements.get("original", False)
            if chosen is None and nominal:
                chosen = len(proposals)
            proposals.append(
                dict(
                    actions=path,
                    path_score=score,
                    nominal=nominal,
                    robust=nominal and all(measurements.values()),
                    measurements=measurements,
                )
            )
        tasks.append(
            dict(
                requested=role,
                width=width,
                scorer_batches=calls,
                scored_action_strings=scored,
                incomplete_stop_paths_removed=early_stops,
                initial_action_ranking=first,
                elapsed_s=perf_counter() - start,
                proposals=proposals,
                chosen_first_nominal=chosen,
                chosen_robust=chosen is not None and proposals[chosen]["robust"],
                any_robust=any(p["robust"] for p in proposals),
            )
        )
    return dict(
        scope="System-level beam search on a manually defined typed action grammar; not raw generation. Known local host, both route references, all ordered sums over visible lengths (including repetitions) and both dependency orders are available. Early FINISH is scored and rejected if the requested construction is absent.",
        ranking="Sum of per-action scores on each path's own prefix. Native nominal KCS checks select the first passing candidate; independent edits evaluate the selection.",
        tasks=tasks,
        selected_and_rebound=sum(t["chosen_robust"] for t in tasks),
        pass_at_k=sum(t["any_robust"] for t in tasks),
    )


def shuffled_grammar_control(root, width, *, napa=False):
    """Freeze CAD grammar, search budget and judge; replace learned rankings with seeded random priorities."""
    scene = NAPAWeb(root) if napa else KCSSection(root)
    rows = []
    memo = {}
    for seed in range(12):
        rng = random.Random(seed)

        def random_priorities(context, actions):
            return [rng.random() for _ in actions]

        trial = typed_trials(scene, random_priorities, width, memo)
        rows.append(
            dict(
                seed=seed,
                tasks=[
                    dict(
                        requested=t["requested"],
                        chosen_first_nominal=t["chosen_first_nominal"],
                        selected_and_rebound=t["chosen_robust"],
                        any_rebound=t["any_robust"],
                        scored_action_strings=t["scored_action_strings"],
                    )
                    for t in trial["tasks"]
                ],
            )
        )
    return dict(
        scope="Same typed grammar and beam width as learned ranking. Random per-action priorities, no model. Twelve predetermined seeds on two unchanged intents, not 24 independent engineering tasks.",
        width=width,
        seeds=rows,
        unique_intents=len(ROUTES),
        passed_by_role={
            role: sum(
                t["selected_and_rebound"]
                for row in rows
                for t in row["tasks"]
                if t["requested"] == role
            )
            for role in ROUTES
        },
        both_intents_passed=sum(
            all(t["selected_and_rebound"] for t in row["tasks"]) for row in rows
        ),
    )


def mounting_trials(predict, root):
    """Decode high-level mate references; solve the resulting mechanical interface."""
    import cadquery as cq
    from assembly_constraints import propose_mates, selected_pair
    from assembly_recommend import alternatives, extend, length_mm
    from cad_sequence import replay
    from workflow_corpus import observed, events

    doc = json.loads((root / "examples" / "bicycle_mount.json").read_bytes())
    mount = doc["mount"]
    frame_doc = {**doc, "history": mount["frame_history"]}
    frame = cq.Shape.cast(replay(frame_doc).construction_shape)
    plate_doc = extend(doc, dict(alternatives(doc, mount))["parallel_slots"])
    plate = cq.Shape.cast(replay(plate_doc).construction_shape)
    fixed = selected_pair(frame, mount["frame_face"], mount["frame_axis"])
    moving = selected_pair(plate, mount["part_face"], mount["part_axis"], moving=True)
    pin = length_mm(doc, mount["pin_diameter"])
    min_opening = min(2 * p.radius for p in [*fixed.ports, *moving.ports])
    body, shoe, datum, axis, normal, key, neighbour = "S4 S3 S0 S5 S2 S1 S6".split()
    measured = [
        "COMP.mount",
        body,
        "DATUM.travel",
        axis,
        "DATUM.normal",
        normal,
        "COMP.shoe",
        shoe,
        "DATUM.seat",
        datum,
        "DATUM.key",
        key,
        "DATUM.neighbour_axis",
        neighbour,
        "FIT.clearance" if pin < min_opening else "FIT.interference",
        "INTERFACE.keyed_linear_guide",
    ]
    rows = []
    for motion in ("slide", "fixed"):
        state, proof, error, history = "FREE", None, None, []
        try:
            for _ in range(5):
                ctx = observed(
                    ["mount_carriage", "MOTION." + motion, "AXIS.travel"],
                    [*measured, "DOF." + state],
                    events(history),
                )
                action = terminated_action(predict, ctx)
                history.append(action)
                if action == FINISH:
                    break
                if state == "FREE" and action == ["OP.mate_plane", shoe, datum, normal]:
                    state = "PLANAR"
                elif state == "PLANAR" and action == [
                    "OP.align_guide",
                    shoe,
                    body,
                    axis,
                ]:
                    state = "AXIAL"
                elif (
                    state == "AXIAL"
                    and action
                    in (["OP.lock_travel", shoe, axis], ["OP.check_travel", shoe, axis])
                    and proof is None
                ):
                    lock = action[0] == "OP.lock_travel"
                    proof, _ = propose_mates(
                        frame,
                        fixed,
                        plate,
                        moving,
                        pin,
                        0.0 if lock else None,
                        "$zero" if lock else None,
                    )
                    state = "FIXED" if proof["pose_dof"] == 0 else "AXIAL"
                else:
                    raise ValueError(
                        "Mate reference, precondition or remaining motion is invalid"
                    )
            else:
                raise ValueError("No stage stop")
        except (ValueError, RuntimeError) as exc:
            error = str(exc)
        passed = (
            error is None
            and proof is not None
            and proof["pose_dof"] == (motion == "slide")
            and (
                motion != "slide"
                or max(proof["travel_interval_m"]) - min(proof["travel_interval_m"])
                >= doc["bindings"]["travel"] - TOPOLOGICAL_MM / MM_PER_M
            )
        )
        rows.append(
            dict(
                motion=motion,
                generated=history,
                passed=bool(passed),
                error=error,
                solver_dof=proof["pose_dof"] if proof else None,
                measured_travel_m=proof["travel_interval_m"] if proof else None,
            )
        )
    return dict(
        source="examples/bicycle_mount.json, slotted plate already manufactured",
        checks="Selected mating references -> native two-pin fixture + SolveSpace mobility and OCCT clearance.",
        cases=rows,
    )


def end_face(shape, direction):
    """Return a unique planar boundary at the requested axial extreme."""
    planes = [
        f
        for f in shape.Faces()
        if f.geomType() == "PLANE" and f.normalAt().dot(direction) > 1 - 1e-8
    ]
    if not planes:
        raise ValueError("Constructed assembly is missing the declared analysis region")
    return max(planes, key=lambda face: face.Center().dot(direction))


def analysis_trials(predict, scene):
    """Ground a port, support and flange/gasket contact pair in the outfitting B-rep."""
    import cadquery as cq
    from naval_piping import build_piping
    from workflow_corpus import observed, events

    plan = scene.lines["service_water"]
    solids = build_piping(plan)
    inlet = end_face(solids[plan["flow"][0]], cq.Vector(-1, 0, 0))
    outlet = end_face(solids[plan["flow"][-1]], cq.Vector(1, 0, 0))
    support = end_face(solids[plan["supports"][0]["id"]], cq.Vector(0, 0, -1))
    flange = next(r for r in plan["items"] if r["kind"] == "flange")
    gasket = next(r for r in plan["items"] if r["kind"] == "gasket")
    seat = end_face(solids[flange["id"]], cq.Vector(1, 0, 0))
    partner = end_face(solids[gasket["id"]], cq.Vector(-1, 0, 0))
    contact_area = seat.intersect(partner).Area()
    if contact_area <= TOPOLOGICAL_MM**2 or seat.distance(partner) > TOPOLOGICAL_MM:
        raise ValueError("No measured flange-gasket surface contact")
    fixed_ref, seat_ref, inlet_ref, outlet_ref, partner_ref, bolt_ref, adjacent_ref = (
        "S4 S6 S0 S3 S2 S1 S5".split()
    )
    bolt_holes = [w for w in seat.innerWires() if len(w.Edges()) == 1]
    if not bolt_holes:
        raise ValueError("No valid bolt-ring wires in flange seat")
    refs = {
        fixed_ref: support,
        inlet_ref: inlet,
        outlet_ref: outlet,
        seat_ref: seat,
        partner_ref: partner,
        adjacent_ref: end_face(solids[gasket["id"]], cq.Vector(1, 0, 0)),
        bolt_ref: min(bolt_holes, key=lambda wire: wire.Length()),
    }
    bank = [
        "REGION.inlet",
        inlet_ref,
        "REGION.support",
        fixed_ref,
        "REGION.outlet",
        outlet_ref,
        "REGION.fastener",
        bolt_ref,
        "REGION.partner",
        partner_ref,
        "REGION.adjacent",
        adjacent_ref,
        "REGION.seat",
        seat_ref,
        "PAIR.contact",
        seat_ref,
        partner_ref,
    ]
    cases = []
    for load_role, port_ref in (("inlet", inlet_ref), ("outlet", outlet_ref)):
        for law in ("bonded", "sliding"):
            history, assignments, error = [], {}, None
            try:
                for _ in range(5):
                    ctx = observed(
                        [
                            "prepare_analysis_regions",
                            "LOAD." + load_role,
                            "CONTACT." + law,
                        ],
                        bank,
                        events(history),
                    )
                    action = terminated_action(predict, ctx)
                    history.append(action)
                    if action == FINISH:
                        break
                    match action:
                        case [
                            "OP.name_support_region" | "OP.name_load_region" as op,
                            region,
                        ] if region in refs:
                            if op in assignments or refs[region].ShapeType() != "Face":
                                raise ValueError("Expected a new load or support face")
                            assignments[op] = region
                        case ["OP.bind_contact", kind, a, b] if a in refs and b in refs:
                            if "contact" in assignments or a == b:
                                raise ValueError("Duplicate contact or self-contact")
                            if refs[a].intersect(refs[b]).Area() <= TOPOLOGICAL_MM**2:
                                raise ValueError(
                                    "Selected regions have no contact area"
                                )
                            assignments["contact"] = [kind, a, b]
                        case _:
                            raise ValueError("Unknown analysis preparation action")
                else:
                    raise ValueError("No stage stop")
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
            spec = {
                "OP.name_support_region": fixed_ref,
                "OP.name_load_region": port_ref,
                "contact": ["CONTACT." + law, seat_ref, partner_ref],
            }
            cases.append(
                dict(
                    load=load_role,
                    contact_law=law,
                    generated=history,
                    passed=error is None and assignments == spec,
                    error=error,
                )
            )
    return dict(
        source="KCS service-water pipe CAD; illustrative declared support, end load and contact laws",
        scope="Geometric region binding and declared contact law only. No mesh, FEA, stress or correlation.",
        flange_gasket_overlap_mm2=contact_area,
        inlet_area_mm2=inlet.Area(),
        outlet_area_mm2=outlet.Area(),
        support_area_mm2=support.Area(),
        cases=cases,
    )


def greedy_trials(predict, scene):
    from workflow_corpus import penetration_context

    routes = scene.inspect(scene.station)
    if any(scene.host not in row["crosses"] for row in routes):
        raise ValueError(
            "Native input changed: at least one visible route misses the division"
        )
    results = []
    for requested in scene.route_symbols:
        for depth in (0, 1, 3):
            history = committed(scene, requested, depth)
            proposals = []
            interventions = {}
            error = None
            try:
                for _ in range(5):
                    context = penetration_context(
                        routes=routes,
                        hosts=[dict(role=scene.host_role, ref=scene.host)],
                        requested_route=requested,
                        requested_host=scene.host_role,
                        history=deepcopy(history),
                        allowance=scene.allowance_symbol,
                        through=True,
                    )
                    action = terminated_action(predict, context)
                    proposals.append(action)
                    if action == FINISH:
                        break
                    history.append(action)
                    scene.construct(history, scene.station, {})
                else:
                    raise ValueError("Stage did not stop within the action budget")
                _, completed = scene.construct(history, scene.station, {})
                if not completed:
                    raise ValueError("Stage stopped before creating a passage")
                for name, station, edits in interventions_for(scene, requested):
                    shape, _ = scene.construct(history, station, edits)
                    interventions[name] = scene.measure(
                        shape, requested, station, edits
                    )
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
            passed = (
                error is None
                and bool(interventions)
                and all(record["passed"] for record in interventions.values())
            )
            results.append(
                dict(
                    requested=requested,
                    committed_steps=depth,
                    generated=proposals,
                    error=error,
                    interventions=interventions,
                    passed=passed,
                )
            )
    return results


def evaluate(
    predict,
    root=ROOT,
    *,
    sample_batch=None,
    score_actions=None,
    pool_size=8,
    seed=314159,
    temperature=0.8,
):
    """Greedy batches receive only the visible context and must return tokens and termination."""
    scene = KCSSection(Path(root))
    results = greedy_trials(predict, scene)
    report = dict(
        source=scene.hull.metadata["source_url"],
        source_sha256=scene.hull.metadata["native_sha256"],
        task="Single passage in the KCS non-watertight transverse division. Two alternative route intents.",
        geometry_scope="Native hull sections, installed straight route axes and as-designed catalogue diameters. Rebinding changes local crossing straight ODs; it does not rebuild catalogue fittings or certify the entire line.",
        input_scope="Role and observed route/host references, no metric values. Three progress states include a fully user-built passage requiring only FINISH.",
        passed_from_empty=sum(
            r["passed"] for r in results if r["committed_steps"] == 0
        ),
        passed_from_crossing=sum(
            r["passed"] for r in results if r["committed_steps"] == 1
        ),
        passed_stop_only=sum(r["passed"] for r in results if r["committed_steps"] == 3),
        cases=results,
        assembly=mounting_trials(predict, Path(root)),
        cae_prep=analysis_trials(predict, scene),
    )
    if sample_batch is not None:
        report["sampled_pool"] = pool_trials(
            scene, sample_batch, pool_size, seed, temperature
        )
    if score_actions is not None:
        report["typed_beam"] = typed_trials(scene, score_actions, pool_size)
    return report


def evaluate_napa(
    predict,
    root=ROOT,
    *,
    sample_batch=None,
    score_actions=None,
    pool_size=8,
    seed=314159,
    temperature=0.8,
):
    """Second vessel; new permitted installation requests on one published OCX plate."""
    scene = NAPAWeb(Path(root))
    results = greedy_trials(predict, scene)
    report = dict(
        source=scene.metadata,
        cases=results,
        passed_from_empty=sum(
            r["passed"] for r in results if r["committed_steps"] == 0
        ),
        passed_from_crossing=sum(
            r["passed"] for r in results if r["committed_steps"] == 1
        ),
        passed_stop_only=sum(r["passed"] for r in results if r["committed_steps"] == 3),
    )
    if sample_batch is not None:
        report["sampled_pool"] = pool_trials(
            scene, sample_batch, pool_size, seed, temperature
        )
    if score_actions is not None:
        report["typed_beam"] = typed_trials(scene, score_actions, pool_size)
    return report


def calibration(root=ROOT, *, napa=False):
    """Exercise the geometric judge with designer-written positive and negative programs."""
    scene = NAPAWeb(Path(root)) if napa else KCSSection(Path(root))
    rows = []
    for role in scene.route_symbols:
        other = next(r for r in scene.route_symbols if r != role)
        correct = committed(scene, role, 3)
        wrong = deepcopy(correct)
        wrong[1] = [
            "OP.derive_bore",
            "REL.sum",
            scene.route_symbols[other][1],
            scene.allowance_symbol,
        ]
        for case, steps, station, edits, expected in [
            ("original", correct, scene.station, {}, True),
            ("move_division", correct, scene.station + 0.16, {}, True),
            (
                "same_od_indistinguishable",
                wrong,
                scene.station,
                {role: 0.10, other: 0.10},
                True,
            ),
            (
                "wrong_dependency_after_edit",
                wrong,
                scene.station,
                {role: 0.11, other: 0.10},
                False,
            ),
            ("wrong_route", committed(scene, other, 3), scene.station, {}, False),
        ]:
            shape, _ = scene.construct(steps, station, edits)
            measurement = scene.measure(shape, role, station, edits)
            rows.append(
                dict(
                    case=case,
                    requested=role,
                    edits_m=edits,
                    expected=expected,
                    agrees=measurement["passed"] == expected,
                    measurement=measurement,
                )
            )
    return dict(
        mode="Native judge calibration with authored controls, no predictions",
        source_sha256=scene.metadata["archive_sha256"]
        if napa
        else scene.hull.metadata["native_sha256"],
        all_expected=all(r["agrees"] for r in rows),
        controls=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--grammar-control", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pool-size", type=int, default=8)
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--typed-beam", action="store_true")
    search.add_argument("--greedy-only", action="store_true")
    parser.add_argument(
        "--napa",
        action="store_true",
        help="Evaluate the independent OCX deck beam instead of KCS",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.calibrate:
        result = calibration(napa=args.napa)
    elif args.grammar_control:
        result = shuffled_grammar_control(ROOT, args.pool_size, napa=args.napa)
    else:
        from hashlib import file_digest
        import torch
        from workflow_runtime import WorkflowPredictor

        torch.set_num_threads(2)
        with args.checkpoint.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            model = WorkflowPredictor.load(stream, device="cpu")
        benchmark = evaluate_napa if args.napa else evaluate
        result = benchmark(
            model.batch,
            sample_batch=None if args.greedy_only else model.batch,
            pool_size=args.pool_size,
            score_actions=model.score_actions if args.typed_beam else None,
        )
        result.update(
            checkpoint_sha256=digest,
            checkpoint=args.checkpoint.name,
            **inference_metadata(model, sampled=not args.greedy_only, typed_beam=args.typed_beam),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    if args.calibrate:
        print(
            "Geometric calibration:",
            sum(r["agrees"] for r in result["controls"]),
            "/",
            len(result["controls"]),
        )
        raise SystemExit(0 if result["all_expected"] else 1)
    if args.grammar_control:
        print(
            "Random grammar rankings, both intents passed:",
            result["both_intents_passed"],
            "/ 12 seeds",
        )
        raise SystemExit(0)
    print(
        "Native rollouts:",
        {
            k: result[k]
            for k in ("passed_from_empty", "passed_from_crossing", "passed_stop_only")
        },
    )
