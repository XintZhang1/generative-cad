import json
from pathlib import Path

from cad_sequence import DIALECT, context, replay, symbolic_view
from deepseek_api import DeepSeek
from evidence import Evidence, ROOT
from history import DesignError
from sequence_model import SequencePolicy, STOP
from symbolic import NeedValues


def accept(doc, branch):
    if branch.get("kind") == "symbol_relation":
        from relation_runtime import accept_relation

        return accept_relation(doc, branch)
    if branch.get("kind") == "mount_example":
        from design_context import empty_for_mount_example

        if not empty_for_mount_example(doc):
            raise DesignError("从空的米制任务载入双孔样件。")
        example = json.loads((ROOT / "examples" / "bicycle_mount.json").read_bytes())
        return {**doc, **example, "context": doc["context"]}
    if branch.get("kind") == "mount":
        from assembly_recommend import accept_mount

        return accept_mount(doc, branch)
    if branch.get("kind") == "scope":
        return {**doc, "design_focus": branch["focus"]}
    event = branch["event"]
    return {
        **doc,
        **(
            {"quantities": {**doc.get("quantities", {}), **branch["quantities"]}}
            if branch.get("quantities")
            else {}
        ),
        "history": [*doc["history"], event],
        "result": event["id"],
        "relations": {**doc["relations"], **branch["relations"]},
        "bindings": {**doc["bindings"], **branch["bindings"]},
    }


class SequenceService:
    def __init__(
        self, evidence=None, policy=None, provider=None, *, kernel_candidate=False
    ):
        self.evidence = evidence or Evidence()
        self.policy = policy
        self.provider = provider or DeepSeek()
        self.kernel_candidate = kernel_candidate
        self.evidence.wake()

    def execute(self, doc, raw=None):
        try:
            return replay(doc)
        except NeedValues:
            raise
        except (DesignError, RuntimeError) as exc:
            key = self.evidence.record(doc, exc, raw)
            self.evidence.wake()
            exc.add_note("CAD incident " + key[:16])
            raise

    def recommend(
        self, current, mode="local", limit=3, *, verified=None, rejected=None
    ):
        if self.policy is None:
            self.policy = SequencePolicy(
                self.evidence.model_dir, kernel_candidate=self.kernel_candidate
            )
        doc = current.document
        factors = self.evidence.factors()
        options = []
        for name, probability, branch in self.policy.options(current):
            scope = (
                DIALECT + ":" + context([*doc["history"], branch["event"]])
                if branch
                else None
            )
            prior = factors.get(scope, 1.0)
            options.append(
                {
                    "op": name,
                    "probability": probability,
                    "modelability": prior,
                    "score": probability * prior,
                    "candidate": branch,
                }
            )
        options.sort(key=lambda x: -x["score"])
        if mode != "local":
            self.assist(doc, options, mode, current.kernel_tokens)
        answer = []
        resolver = None
        for rank, option in enumerate(options):
            option["rank_before_replay"] = rank
            branch = option["candidate"]
            if branch is None:
                option["status"] = "finish"
            else:
                if doc.get("symbol_sources"):
                    from relation_runtime import RelationResolver, next_parameter

                    draft = next_parameter(doc, branch)
                    if draft:
                        if resolver is None:
                            resolver = RelationResolver(
                                current, self.evidence.model_dir, mode, self.provider
                            )
                        linked, audit = resolver.resolve(draft)
                        branch["relations"].update(linked["relations"])
                        for name in linked["relations"]:
                            branch["bindings"].pop(name, None)
                        branch["quantities"] = {
                            k: t
                            for k, t in draft["quantities"].items()
                            if k not in doc.get("quantities", {})
                        }
                        option["symbol_prediction"] = audit
                missing = [n for n, v in branch["bindings"].items() if v is None]
                if missing:
                    option.update(status="needs_binding", unbound=missing)
                else:
                    proposed = accept(doc, branch)
                    try:
                        execution = replay(proposed)
                    except NeedValues as exc:
                        option.update(status="needs_binding", unbound=exc.names)
                    except (DesignError, RuntimeError) as exc:
                        case = self.evidence.record(proposed, exc)
                        self.evidence.wake()
                        if rejected is not None:
                            rejected.append(
                                {
                                    "rank": rank,
                                    "candidate": option["op"],
                                    "failed_step": getattr(exc, "index", None),
                                    "status": getattr(
                                        exc, "status", "operation_failed"
                                    ),
                                    "case": case,
                                }
                            )
                        continue
                    else:
                        option["status"] = "executed"
                        if verified is not None:
                            verified[branch["event"]["id"]] = execution
            answer.append(option)
            if len(answer) >= limit:
                break
        return answer

    def assist(self, doc, options, mode, kernel_tokens=()):
        view, aliases = symbolic_view(doc, with_aliases=True)
        view["kernel_state"] = list(kernel_tokens)
        if doc.get("context"):
            from design_context import model_context, text_context

            view["design_context"] = model_context(text_context(doc))
            if doc.get("design_focus"):
                view["focus"] = model_context(doc["design_focus"])
        previous = {v: k for k, v in aliases.items()}
        shortlist = options[:6]
        symbols, choices = {}, {}
        for i, item in enumerate(shortlist):
            key = f"C{i}"
            branch = item["candidate"]
            slots = {
                f"N{j}": n for j, n in enumerate(branch["bindings"] if branch else [])
            }
            if branch and doc.get("symbol_sources"):
                from relation_runtime import next_parameter, request_slots

                draft = next_parameter(doc, branch)
                if draft:
                    _, target, width = request_slots(draft)
                    slots = {k: n for k, n in slots.items() if n not in (target, width)}
            symbols[key] = slots
            choices[key] = {"op": item["op"], "new_symbols": list(slots)}
        answer = self.provider.generate(
            mode,
            'Use the design task, selected focus, measured kernel state and symbolic CAD history to choose a feasible next operation. Return JSON {"choice":"C…","relations":{}}. '
            "Optional relations map new N slots to [equal|half|double|opposite, existing S slot]. "
            "Suggest relations only when supported by the history. Never assign metric values.",
            {"prefix": view, "choices": choices},
        )
        key = answer.get("choice")
        if key not in choices:
            raise DesignError("DeepSeek returned a choice outside the grammar.")
        selected = shortlist[int(key[1:])]
        branch = selected["candidate"]
        links = answer.get("relations", {})
        if not isinstance(links, dict):
            raise DesignError("Invalid symbolic relations.")
        for slot, expr in links.items():
            if (
                slot not in symbols[key]
                or not isinstance(expr, list)
                or len(expr) != 2
                or expr[0] not in ("equal", "half", "double", "opposite")
                or expr[1] not in previous
            ):
                raise DesignError(
                    "DeepSeek proposed an unbound or non-symbolic relation."
                )
            name = symbols[key][slot]
            branch["bindings"].pop(name)
            branch["relations"][name] = {"kind": expr[0], "args": [previous[expr[1]]]}
        # The provider chooses among the current version's admissible candidates.
        selected["adviser"] = mode
        selected["score"] += shortlist[0]["score"] * selected["modelability"]
        options.sort(key=lambda x: -x["score"])
        if mode == "teacher":
            from hashlib import sha256

            path = self.evidence.home / "teacher"
            path.mkdir(exist_ok=True)
            record = json.dumps(
                {
                    "version": self.evidence.version,
                    "prefix": view,
                    "choices": choices,
                    "label": answer,
                    "source": "DeepSeek-V4.1-Flash/max",
                },
                sort_keys=True,
            )
            (path / (sha256(record.encode()).hexdigest() + ".json")).write_text(
                record, encoding="utf8"
            )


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


def checked_rollout(service, initial, mode, horizon):
    current = initial
    selected, alternatives, log = [], [], []
    first = None
    for expansion in range(2 * horizon):
        verified, rejected = {}, []
        options = service.recommend(
            current,
            mode if expansion == 0 else "local",
            verified=verified,
            rejected=rejected,
        )
        if first is None:
            first = options
        if rejected:
            log.append({"depth": len(selected), "rejected": rejected})
        preferred = options[0] if options else None
        if (
            preferred
            and preferred["op"] == STOP
            and (
                len(options) > 1
                or not any(
                    r["rank"] < preferred["rank_before_replay"] for r in rejected
                )
            )
        ):
            return current, selected, first, log, "finish"
        choices = [o for o in options if o["op"] != STOP]
        if not choices:
            if not alternatives:
                return current, selected, first, log, "no_verified_continuation"
            failed_depth = len(selected)
            current, selected, choices, verified = alternatives.pop()
            log.append({"backtrack_from": failed_depth, "resume_depth": len(selected)})
        best = choices[0]
        if choices[1:]:
            alternatives.append((current, selected, choices[1:], verified))
        selected = [*selected, best]
        if best["status"] == "needs_binding":
            return current, selected, first, log, "needs_binding"
        current = verified[best["candidate"]["event"]["id"]]
        if len(selected) == horizon:
            return current, selected, first, log, "horizon"
    return current, selected, first, log, "search_budget"


def predict(
    doc, out, mode="local", horizon=3, service=None, raw=None, kernel_candidate=False
):
    from kernel import write_step

    if not 1 <= horizon <= 32:
        raise ValueError("Choose 1 to 32 steps.")
    service = service or SequenceService(kernel_candidate=kernel_candidate)
    try:
        working = service.execute(doc, raw)
    except NeedValues as exc:
        from relation_runtime import pending_request

        draft = pending_request(doc, exc.names)
        if draft is None:
            raise
        working = service.execute(draft, raw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    import tempfile

    # A run gets its own directory, so a pending branch cannot inherit an older STEP or PNG.
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    if working.shape is not None:
        write_step(working.shape, directory / "current.step")
        from local_topology import save

        save(working.shape, directory / "current.gcad", working.document)
    simplified = working.document
    initial_kernel_state = working.kernel_tokens
    (directory / "source.json").write_text(
        raw if raw is not None else json.dumps(doc, ensure_ascii=False), encoding="utf8"
    )
    (directory / "simplified.json").write_text(
        json.dumps(simplified, indent=2), encoding="utf8"
    )
    if simplified.get("relation_request"):
        from relation_runtime import predict_relation

        return predict_relation(working, service, directory, mode)
    if not simplified["history"] and simplified.get("context"):
        from design_context import (
            bicycle_mount_focus,
            empty_for_mount_example,
            initial_advice,
            text_context,
        )

        if simplified.get("design_focus"):
            choices = [
                {
                    "op": "在 " + plane + " 面建立建模基准",
                    "status": "reference",
                    "candidate": {
                        "event": {"id": "datum", "op": "Workplane", "args": [plane]},
                        "relations": {},
                        "bindings": {},
                    },
                }
                for plane in ("XZ", "XY", "YZ")
            ]
            if bicycle_mount_focus(
                simplified["design_focus"]
            ) and empty_for_mount_example(simplified):
                choices.insert(
                    0,
                    {
                        "op": "载入下管双孔安装样件，可编辑尺寸与布局",
                        "status": "reference_example",
                        "candidate": {"kind": "mount_example"},
                    },
                )
        else:
            choices = [
                {
                    "op": s,
                    "status": "task_choice",
                    "candidate": {"kind": "scope", "focus": s},
                }
                for s in initial_advice(
                    text_context(simplified), mode, service.provider
                )
            ]
        result = {
            "kind": "design_context",
            "context": text_context(simplified),
            "stop": "choose_scope"
            if not simplified.get("design_focus")
            else "choose_datum",
            "recommendations": choices,
            "directory": str(directory),
            "version": service.evidence.version,
        }
        (directory / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return result
    if simplified.get("mount"):
        from assembly_recommend import predict_mount

        return predict_mount(working, service, mode, directory)
    working, selected, first, trace, stop = checked_rollout(
        service, working, mode, horizon
    )
    if stop in ("finish", "horizon") and working.shape is not None:
        write_step(working.shape, directory / "predicted.step")
        from local_topology import save

        save(working.shape, directory / "predicted.gcad", working.document)
        preview(working.shape, directory / "predicted.png")
    elif working.shape is not None:
        preview(working.shape, directory / "current.png")
    result = {
        "version": service.evidence.version,
        "kernel_state": initial_kernel_state,
        "conditioning": getattr(service.policy, "state_status", "external_policy"),
        "directory": str(directory),
        "stop": stop,
        "recommendations": first,
        "rollout": selected,
        "recovery_trace": trace,
        "volume_mm3": working.volume,
        "volume_m3": working.volume / 1000**3,
        "steps": len(simplified["history"]),
    }
    if simplified.get("context"):
        result["context"] = simplified["context"]
        if simplified.get("design_focus"):
            result["design_focus"] = simplified["design_focus"]
        elif mode == "local":
            from design_context import initial_advice

            result["design_decisions"] = initial_advice(simplified["context"])
    (directory / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    return result
