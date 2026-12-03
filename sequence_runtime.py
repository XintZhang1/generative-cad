"""Generic CAD completion and replay. Each next operation is authored by DeepSeek."""

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from cad_decision_loop import DecisionLoop
from cad_environment import CadEnvironment
from cad_sequence import canonical
from deepseek_api import DeepSeek, ProviderError
from evidence import Evidence, ROOT
from history import DesignError
from scene_generation import dump


SAFETY_STEPS = 32


def step_budget(horizon):
    if horizon is None:
        return SAFETY_STEPS
    if type(horizon) is not int or not 1 <= horizon <= SAFETY_STEPS:
        raise ValueError(f"Choose 1 to {SAFETY_STEPS} steps or omit the limit.")
    return horizon


def document_digest(doc):
    return sha256(
        json.dumps(
            doc,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def accept(doc, branch):
    if branch.get("parent") != document_digest(doc):
        raise DesignError("This proposal belongs to a different design revision.")
    env = CadEnvironment(doc)
    return env.apply(env.initial, branch["decision"]).document


def accept_from_editor(live_document, prepared_document, branch):
    if "source_parent" not in branch:
        return accept(live_document, branch)
    if document_digest(live_document) != branch["source_parent"]:
        raise DesignError("The editor has changed since this proposal was prepared.")
    return accept(prepared_document, branch)


class SequenceService:
    def __init__(self, evidence=None, provider=None):
        self.evidence = (
            evidence if evidence is not None else Evidence(device="cad-environment")
        )
        self.provider = provider if provider is not None else DeepSeek()

    def environment(self, doc, mode, *, stage=None):
        from plate_import import import_plate, is_plate
        from process_stage import stage_contract, stage_identity, stage_observation

        if is_plate(doc):
            doc = import_plate(doc)
        automatic = doc.get("process_planning") == "auto"
        previous = doc.get("stage_plan") if automatic else None
        saved = stage_contract(previous["process_stage"]) if previous else None
        active = stage if stage is not None else saved
        if active is not None:
            doc = {**doc, "process_stage": active}
        env = CadEnvironment(doc, self.evidence, maintain_authored=mode != "local")
        if not automatic:
            return env
        from stage_planning import create_plan

        current = env.initial.execution
        if saved and (
            current is None
            or mode == "local"
            or not stage_observation(saved, current)["complete"]
        ):
            plan = previous
        elif current is None or mode == "local":
            return env
        else:
            plan = create_plan(current, self.provider, mode=mode, previous=previous)
        planned = stage_contract(plan["process_stage"])
        if planned is None or (
            stage is not None and stage_identity(stage) != stage_identity(planned)
        ):
            raise DesignError(
                "The process plan must match the explicitly requested stage."
            )
        if plan is previous:
            return env
        return CadEnvironment(
            {
                **env.initial.document,
                "stage_plan": plan,
                "process_stage": stage if stage is not None else planned,
            },
            self.evidence,
            maintain_authored=mode != "local",
        )


def predict(
    doc, out, mode="assist", horizon=None, service=None, raw=None, *, stage=None
):
    budget = step_budget(horizon)
    service = service or SequenceService()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    (folder / "source.json").write_text(
        raw if raw is not None else json.dumps(doc, ensure_ascii=False), encoding="utf8"
    )
    result = {
        "directory": str(folder),
        "version": service.evidence.version,
        "recommendations": [],
        "rollout": [],
        "executed_actions": 0,
    }
    with (folder / "interaction.jsonl").open("x", encoding="utf8") as stream:

        def journal(event):
            job = os.getenv("CAD_REPLAY_JOURNAL")
            if job:
                (Path(job) / "activity").touch()
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

        try:
            env = service.environment(doc, mode, stage=stage)
        except ProviderError as exc:
            result.update(stop="provider_error", error=str(exc))
        else:
            first = env.initial.document
            dump(folder / "simplified.json", canonical(first))
            dump(folder / "authored.json", first)
            loop = DecisionLoop(env, service.provider, mode=mode, journal=journal)
            for _ in range(budget):
                proposal = loop.suggest()
                status = proposal["status"]
                if status != "verified":
                    result.update(stop=status)
                    for k in ("error", "question", "dialogue"):
                        if k in proposal:
                            result[k] = proposal[k]
                    break
                action = proposal["decision"]
                if action["kind"] == "finish":
                    loop.accept(proposal["ticket"], actor="speculative_rollout")
                    result.update(
                        stop="model_finish", completion_checks=proposal["observed"]
                    )
                    break
                op = action["step"][2] if action["kind"] == "cad" else action["kind"]
                if not result["rollout"]:
                    result["recommendations"].append(
                        {
                            "op": op,
                            "status": "verified",
                            "task_reason": action.get(
                                "reason", action.get("label", "")
                            ),
                            "candidate": {
                                "parent": document_digest(first),
                                "source_parent": document_digest(doc),
                                "decision": action,
                            },
                        }
                    )
                loop.accept(proposal["ticket"], actor="speculative_rollout")
                result["rollout"].append(action)
            else:
                result["stop"] = "user_limit" if horizon is not None else "safety_limit"
            result["provider_usage"] = loop.usage
            result.update(
                executed_actions=len(result["rollout"]),
                environment=loop.observe(),
                document=loop.current.document,
            )
            if loop.current.missing:
                result["unbound"] = list(loop.current.missing)
            execution = loop.current.execution
            if execution and execution.shape is not None:
                from kernel import write_step
                from local_topology import save

                basename = "predicted" if result["rollout"] else "current"
                write_step(execution.shape, folder / (basename + ".step"))
                save(
                    execution.shape,
                    folder / (basename + ".gcad"),
                    loop.current.document,
                )
                if (
                    result["stop"] == "model_finish"
                    and (service.evidence.model_dir / "diffusion.pt").is_file()
                ):
                    try:
                        if preview(
                            execution.shape,
                            folder / "predicted.png",
                            service.evidence.model_dir,
                        ):
                            result["preview"] = "predicted.png"
                    except (ValueError, RuntimeError, OSError) as exc:
                        result["preview_error"] = str(exc)
    result["stop_reason"] = result["stop"]
    dump(folder / "result.json", result)
    return result


def preview(shape, path, model_dir=None, size=240):
    import cadquery as cq
    import torch
    from command_lm import device_for_run
    from diffusion import Denoiser, sample
    from rendering import conditions, fit_camera, save_rgb, triangles

    if shape is None or not cq.Shape.cast(shape).Faces():
        return False
    model = Denoiser()
    model.load_state_dict(
        torch.load(
            (model_dir or ROOT / "models") / "diffusion.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.to(device_for_run()).eval()
    mesh = triangles(shape)
    buffer = conditions(mesh, fit_camera([mesh]), size)
    save_rgb(sample(model, buffer[None])[0], path)
    return True
