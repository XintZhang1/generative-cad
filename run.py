"""Run a user's modelling history, validate alternatives and render a predicted completion."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont
import torch

from diffusion import Denoiser, sample
from history import DesignError, members, validate_feature
from kernel import State, advance, difference, read_step, write_step
from command_lm import MODELS, device_for_run, load_lm
from symbolic import (
    NeedValues,
    as_document,
    commands,
    instantiate,
    language,
    numeric_events,
    simplified,
    LABEL,
)
from prepare import ROOT, write_json
from rendering import conditions, fit_camera, render_input_id, save_rgb, studio_rgb, triangles


EXAMPLE = ROOT / "examples" / "mounting_plate.json"
LABELS = {
    **{k.lower(): v for k, v in LABEL.items()},
    "finish": "结束建模",
    "plate": "底板",
    "holes": "多孔切除",
    "edit": "修改尺寸",
}


def elapsed(start):
    return round((perf_counter() - start) * 1000, 2)


@dataclass
class Analysis:
    doc: dict
    events: list
    ops: list
    state: State
    proof: dict
    candidates: list
    timing: dict


@dataclass
class Forecast:
    index: int
    actions: list
    operations: list
    next_state: State | None
    final_state: State | None
    stop_reason: str
    milliseconds: float
    unbound: list


def accepted(doc, candidate):
    if candidate["operation"] is None:
        return doc
    return {
        **doc,
        "history": [*doc["history"], candidate["operation"]],
        "relations": {**doc["relations"], **candidate["new_relations"]},
        "bindings": {**doc["bindings"], **candidate["new_symbols"]},
    }


class Engine:
    def __init__(self, model_dir=MODELS, device=None, evidence=None, *, tessellate=triangles):
        from evidence import Evidence

        self.evidence = evidence or Evidence(model_dir=model_dir, device=device or "auto")
        self.evidence.wake()
        self.last_projection = None
        self.tessellate = tessellate
        self.model_dir, self.public_policy = model_dir, None
        self.device = torch.device(device) if device else device_for_run()
        self.policy = load_lm(model_dir, self.device)
        self.diffusion = Denoiser()
        self.diffusion.load_state_dict(
            torch.load(model_dir / "diffusion.pt", map_location="cpu", weights_only=True)
        )
        self.diffusion.to(self.device).eval()

    def recommend(self, doc, ops, state, limit):
        from cad_sequence import context
        prefix, _ = language(doc, ops)
        result = []
        factors=self.evidence.factors()
        def proposals():
            for cmd,score in self.policy.rank(prefix,commands(ops)):
                op, updated = instantiate(doc, ops, cmd)
                prior=factors.get("plate:"+context([*doc["history"],op]),1.0) if factors and op is not None else 1.0
                yield score*prior,score,prior,cmd,op,updated
        ranked=sorted(proposals(),key=lambda v:-v[0]) if factors else proposals()
        for weighted,score,prior,cmd,op,updated in ranked:
            missing, next_state = [], state
            if op is not None:
                try:
                    f = numeric_events(updated, [op])[0]
                    for member in members(f):
                        validate_feature(member)
                    next_state = advance(state, f)
                except NeedValues as exc:
                    missing, next_state = exc.names, None
                except (ValueError, RuntimeError) as exc:
                    failed={**updated,"history":[*doc["history"],op]}
                    self.evidence.record(failed,exc)
                    self.evidence.wake()
                    continue
            candidate = {
                "action": "finish" if cmd[0] == "STOP" else cmd[0].lower(),
                "probability": score,
                "modelability": prior,
                "score": weighted,
                "command": list(cmd),
                "operation": op,
                "unbound": missing,
                "new_relations": {n: v for n, v in updated["relations"].items() if n not in doc["relations"]},
                "new_symbols": {n: v for n, v in updated["bindings"].items() if n not in doc["bindings"]},
            }
            result.append((candidate, next_state))
            if len(result) == limit:
                break
        return result

    def analyze(self, source):
        start = perf_counter()
        doc = as_document(source)
        try:
            ops, state, proof = simplified(doc)
        except NeedValues:
            raise
        except (ValueError,RuntimeError) as exc:
            self.evidence.record(doc,exc)
            self.evidence.wake()
            raise
        geometry_ms = elapsed(start)
        start = perf_counter()
        candidates = self.recommend(doc, ops, state, 3)
        return Analysis(
            doc,
            doc["history"],
            ops,
            state,
            proof,
            candidates,
            {"simplify_and_verify_ms": geometry_ms, "rank_and_validate_ms": elapsed(start)},
        )

    def forecast(self, analysis, index=0, limit=None):
        from sequence_runtime import step_budget
        budget = step_budget(limit)
        if not 0 <= index < len(analysis.candidates):
            raise DesignError("Choose a listed candidate.")
        start = perf_counter()
        picked, next_state = analysis.candidates[index]
        after = next_state
        ops, actions, state, doc = list(analysis.ops), [], analysis.state, analysis.doc
        while picked["operation"] is not None and len(actions) < budget:
            actions.append(picked)
            doc = accepted(doc, picked)
            if picked["unbound"]:
                return Forecast(
                    index,
                    actions,
                    [*ops, picked["operation"]],
                    next_state,
                    None,
                    "needs_binding",
                    elapsed(start),
                    picked["unbound"],
                )
            op = picked["operation"]
            if op["op"] in ("hole", "holes") and ops[-1]["op"] in ("hole", "holes"):
                ops, state, _ = simplified(doc)
            else:
                # The candidate has already passed SolveSpace and OCC. Reuse its exact solid.
                ops, state = [*ops, op], after
            picked, after = self.recommend(doc, ops, state, 1)[0]
        reason = "model_finish" if picked["operation"] is None else (
            "safety_limit" if limit is None else "step_limit"
        )
        return Forecast(index, actions, ops, next_state, state, reason, elapsed(start), [])

    def frames(self, analysis, forecast, size=288, azimuth=-55, steps=8, seed=103):
        if not 48 <= size <= 640:
            raise ValueError("Use a preview resolution between 48 and 640 pixels.")
        start = perf_counter()
        states = [s for s in (analysis.state, forecast.next_state, forecast.final_state) if s is not None]
        unique_states = {id(s): s for s in states}
        shapes = [s.shape for s in unique_states.values()]

        def view_key():
            return size, azimuth, tuple(render_input_id(s) for s in shapes)

        before = view_key()
        previous = self.last_projection
        if previous is not None and before in previous[0]:
            projected = previous[1]
        else:
            meshes = [self.tessellate(s) for s in shapes]
            camera = fit_camera(meshes, azimuth)
            projected = tuple(conditions(mesh, camera, size) for mesh in meshes)
            self.last_projection = ((before, view_key()), projected)
        buffers = dict(zip(unique_states, projected))
        exact = {"current": studio_rgb(buffers[id(analysis.state)])}
        if forecast.next_state:
            exact["next"] = studio_rgb(buffers[id(forecast.next_state)])
        if forecast.final_state is None:
            return exact, {"mesh_and_project_ms": elapsed(start), "ddim_ms": None}
        final = buffers[id(forecast.final_state)]
        exact["reference"] = studio_rgb(final)
        geometry_ms = elapsed(start)
        start = perf_counter()
        predicted = sample(self.diffusion, final[None], steps, seed)[0]
        timing = {"mesh_and_project_ms": geometry_ms, "ddim_ms": elapsed(start)}
        return {**exact, "predicted": predicted}, timing


def summary_line(op):
    kind = op["op"]
    if kind == "holes":
        return f"{len(op['items'])} 孔一次切除"
    if kind == "plate":
        return f"{op['length']} × {op['width']} × {op['thickness']}"
    if kind in ("hole", "bore", "boss"):
        details = f"R {op['radius']}"
        if kind == "boss":
            details += f"  高 {op['height']}"
        if kind == "bore":
            details += f"  参照 {op['on']}"
        return details
    if kind == "pocket":
        return f"{op['length']} × {op['width']}  深 {op['depth']}"
    return ", ".join(f"{k}={v}" for k, v in op.items() if k not in ("op", "target"))


def comparison(images, analysis, forecast):
    tile = images["current"].shape[0]
    margin = 24
    canvas = Image.new("RGB", (3 * tile + 4 * margin, tile + 101), "white")
    draw = ImageDraw.Draw(canvas)
    chinese = Path("C:/Windows/Fonts/msyh.ttc").exists()
    if chinese:
        title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 21)
        body = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    else:
        title, body = ImageFont.load_default(size=21), ImageFont.load_default(size=14)
    picked = analysis.candidates[forecast.index][0]
    if chinese:
        headers = ["当前实体", "推荐的下一步", "预测的完工外观"]
        if forecast.stop_reason != "model_finish":
            headers[2] = "推演到当前上限" if forecast.stop_reason == "step_limit" else "待绑定的预测"
        footers = [
            f"{len(analysis.events)} 条历史记录 → {len(analysis.ops)} 个建模步骤",
            LABELS[picked["action"]]
            + ("  " + summary_line(picked["operation"]) if picked["operation"] else ""),
            f"向前推演 {len(forecast.actions)} 步 · 条件扩散预览",
        ]
        if "HEIGHT_EQ_PLATE" in picked["command"] and "CENTER" in picked["command"]:
            footers[1] = "凸台居中 · 高度等于板厚"
        if forecast.actions and "HALF_PARENT_RADIUS" in forecast.actions[-1]["command"]:
            footers[2] = "同轴通孔 · 半径等于凸台半径的一半"
    else:
        headers = ["Current part", "Suggested next step", "Predicted completion"]
        footers = [
            f"{len(analysis.events)} events to {len(analysis.ops)} features",
            picked["action"],
            f"{len(forecast.actions)} predicted steps | conditional diffusion",
        ]
    for i, key in enumerate(("current", "next", "predicted")):
        x = margin + i * (tile + margin)
        draw.text((x, 12), headers[i], font=title, fill="#1b353f")
        if key in images:
            canvas.paste(Image.fromarray(images[key]), (x, 49))
        else:
            draw.text((x, 75), "待赋值" if chinese else "Unbound symbols", fill="#39545d", font=body)
        draw.text((x, tile + 60), footers[i], font=body, fill="#39545d")
    return canvas


def export(out, engine, analysis, forecast, images, timing, steps, seed, azimuth):
    if forecast.final_state is None and (out / "predicted.step").exists():
        out = out / "pending"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temporary:
        dest = Path(temporary)
        roundtrip = {}
        for key, state in (("current", analysis.state), ("predicted", forecast.final_state)):
            if state is None:
                continue
            path = dest / f"{key}.step"
            write_step(state.shape, path)
            proof = difference(state.shape, read_step(path))
            if not proof["equivalent"]:
                raise DesignError(f"{key} STEP round-trip mismatch: {proof}")
            roundtrip[key] = proof
        for key, rgb in images.items():
            save_rgb(rgb, dest / f"{key}.png")
        comparison(images, analysis, forecast).save(dest / "comparison.png")
        tokens, relations = language(analysis.doc, analysis.ops)
        write_json(dest / "simplified.json", {**analysis.doc, "history": analysis.ops})
        design = analysis.doc
        for action in forecast.actions:
            design = accepted(design, action)
        write_json(dest / "predicted.json", {**design, "history": forecast.operations})
        result = {
            "units": "mm",
            "input_document": analysis.doc,
            "simplified": analysis.ops,
            "model_input_tokens": tokens,
            "symbol_relations": relations,
            "unbound": forecast.unbound,
            "equivalence": analysis.proof,
            "current_volume_mm3": analysis.state.volume,
            "recommended": [c for c, _ in analysis.candidates],
            "selected_index": forecast.index,
            "predicted_actions": forecast.actions,
            "predicted_program": forecast.operations,
            "stop_reason": forecast.stop_reason,
            "predicted_volume_mm3": forecast.final_state.volume if forecast.final_state else None,
            "step_roundtrip": roundtrip,
            "device": str(engine.device),
            "output_directory": str(out.resolve()),
            "preview": {
                "ddim_steps": steps,
                "seed": seed,
                "size": images["current"].shape[0],
                "azimuth_deg": azimuth,
                "elevation_deg": 36,
            },
            "timing": {**analysis.timing, "rollout_ms": forecast.milliseconds, **timing},
        }
        write_json(dest / "result.json", result)
        # Publish the manifest last, once the geometry and images have passed verification.
        for path in sorted(dest.iterdir(), key=lambda p: p.name == "result.json"):
            path.replace(out / path.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, nargs="?", default=ROOT / "examples" / "flanged_sleeve.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--candidate", type=int, default=1, help="one-based validated candidate")
    parser.add_argument("--horizon", type=int, help="Optional maximum number of CAD edits (1–32).")
    parser.add_argument("--plan-stage", action="store_true", help="Replay the generic document's saved stage_plan.")
    parser.add_argument("--size", type=int, default=288)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--azimuth", type=float, default=-55)
    parser.add_argument("--bind", action="append", default=[], metavar="SYMBOL=MM")
    parser.add_argument("--historical-plate", action="store_true", help="Run the archived plate decoder benchmark.")
    args = parser.parse_args()
    out = args.out or ROOT / "out" / args.history.stem
    raw=args.history.read_text(encoding="utf-8-sig")
    source=json.loads(raw)
    from cad_sequence import is_sequence
    from plate_import import is_plate
    if is_sequence(source) or (is_plate(source) and not args.historical_plate):
        from cad_studio import load_bytes
        from sequence_runtime import SequenceService
        service=SequenceService()
        source=load_bytes(args.history.read_bytes(),".json",service.evidence.home)
        if args.plan_stage:
            source["process_planning"] = "auto"
        for assignment in args.bind:
            name,val=assignment.split("=",1)
            source.setdefault("bindings",{})[name]=float(val)
        from isolated_replay import run
        print(json.dumps(run(source,out,horizon=args.horizon),ensure_ascii=False))
        return
    if args.plan_stage or isinstance(source, dict) and source.get("process_planning") == "auto":
        parser.error("Process stages require a general CAD sequence with its dialect.")
    if not args.historical_plate:
        parser.error("This file uses the archived plate dialect. Use its explicit --historical-plate benchmark or open a general CAD history.")
    events = as_document(source)
    for assignment in args.bind:
        name, val = assignment.split("=", 1)
        events["bindings"][name] = float(val)
    engine = Engine(args.models)
    analysis = engine.analyze(events)
    forecast = engine.forecast(analysis, args.candidate - 1, args.horizon)
    images, timing = engine.frames(analysis, forecast, args.size, args.azimuth, args.steps, args.seed)
    result = export(out, engine, analysis, forecast, images, timing, args.steps, args.seed, args.azimuth)
    print(f"{len(analysis.events)} events -> {len(analysis.ops)} operations")
    print("Forecast:", [a["action"] for a in forecast.actions], forecast.stop_reason)
    print("Equivalence:", analysis.proof)
    print("Timings (ms):", result["timing"])
    print(result["output_directory"])


if __name__ == "__main__":
    main()
