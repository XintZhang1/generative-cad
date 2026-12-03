import json
from contextvars import ContextVar
from dataclasses import replace
from inspect import Parameter, signature
from pathlib import Path

from cad_sequence import DIALECT, context, replay, symbolic_view
from deepseek_api import DeepSeek, FAMILY
from evidence import Evidence, ROOT
from history import DesignError
from process_stage import stage_contract, stage_observation
from sequence_model import SequencePolicy, STOP
from sequence_runtime import preview
from symbolic import NeedValues


SAFETY_STEPS = 32
_rollout_records_failures = ContextVar("rollout_records_failures", default=None)


def step_budget(horizon):
    if horizon is None:
        return SAFETY_STEPS
    if type(horizon) is not int or not 1 <= horizon <= SAFETY_STEPS:
        raise ValueError(f"Choose 1 to {SAFETY_STEPS} steps or omit the limit.")
    return horizon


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

    def execute(self, doc, raw=None, *, mode="assist"):
        if mode != "local":
            self.evidence.wake()
        try:
            return replay(doc)
        except NeedValues:
            raise
        except (DesignError, RuntimeError) as exc:
            if mode != "local":
                key = self.evidence.record(doc, exc, raw)
                self.evidence.wake()
                exc.add_note("CAD incident " + key[:16])
            raise

    def recommend(
        self,
        current,
        mode="local",
        limit=3,
        *,
        verified=None,
        rejected=None,
        stage=None,
        record_failures=None,
    ):
        if record_failures is None:
            record_failures = _rollout_records_failures.get()
            if record_failures is None:
                record_failures = mode != "local"
        if self.policy is None:
            self.policy = SequencePolicy(
                self.evidence.model_dir, kernel_candidate=self.kernel_candidate
            )
        doc = current.document
        factors = self.evidence.factors()
        options = []
        for name, probability, branch in self.policy.options(current):
            if stage and name not in stage["allowed_ops"]:
                continue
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
        if mode != "local" and options:
            self.assist(doc, options, mode, current.kernel_tokens, stage)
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
                        case = None
                        if record_failures:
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

    def assist(self, doc, options, mode, kernel_tokens=(), stage=None):
        view, aliases = symbolic_view(doc, with_aliases=True)
        view["kernel_state"] = list(kernel_tokens)
        if stage:
            view["process_stage"] = stage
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
                    "source": FAMILY + "/non-thinking"
                    if isinstance(self.provider, DeepSeek)
                    else type(self.provider).__name__,
                },
                sort_keys=True,
            )
            (path / (sha256(record.encode()).hexdigest() + ".json")).write_text(
                record, encoding="utf8"
            )


def rollout_evidence_options(service, record):
    """Only explicit keywords and transparent __wrapped__ contracts opt into the extension.

    An opaque adapter owns its forwarded arguments. Standard inner services can still
    read the run policy from context when the adapter leaves it unspecified.
    """
    visited = set()
    while service is not None and id(service) not in visited:
        visited.add(id(service))
        try:
            method = getattr(service, "recommend", service)
            parameters = signature(method).parameters
        except (AttributeError, ValueError, TypeError):
            break
        option = parameters.get("record_failures")
        if option is not None and option.kind in (
            Parameter.KEYWORD_ONLY,
            Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return {"record_failures": record}
        if not any(p.kind == Parameter.VAR_KEYWORD for p in parameters.values()):
            break
        service = getattr(service, "__wrapped__", None)
    return {}


def checked_rollout(
    service, initial, mode="local", horizon=None, *, stage=None, evidence_target=None
):
    """A caller can identify the inner service of an existing transparent adapter.

    Pass evidence_target=adapter.service only if the adapter forwards keywords
    unchanged. Recommendations continue to be invoked on the original adapter.
    """
    budget = step_budget(horizon)
    record = mode != "local"
    evidence_options = rollout_evidence_options(
        service if evidence_target is None else evidence_target, record
    )
    stage = stage_contract(
        stage if stage is not None else initial.document.get("process_stage")
    )
    current = initial
    selected, alternatives, log = [], [], []
    first = None
    for expansion in range(2 * budget + 1):
        if stage:
            observation = stage_observation(stage, current)
            log.append({"depth": len(selected), "stage": observation})
            if observation["unbound"]:
                return current, selected, first or [], log, "needs_binding"
            if observation["complete"]:
                return current, selected, first or [], log, "stage_complete"
        if len(selected) == budget:
            return (
                current,
                selected,
                first or [],
                log,
                "safety_limit" if horizon is None else "horizon",
            )
        if expansion == 2 * budget:
            break
        verified, rejected = {}, []
        token = _rollout_records_failures.set(record)
        try:
            options = service.recommend(
                current,
                mode if expansion == 0 else "local",
                verified=verified,
                rejected=rejected,
                **evidence_options,
                **({"stage": stage} if stage else {}),
            )
        finally:
            _rollout_records_failures.reset(token)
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
            log.append(
                {
                    "depth": len(selected),
                    "decision": STOP,
                    "source": preferred.get("adviser", "local"),
                }
            )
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
    return current, selected, first, log, "search_budget"


def predict(
    doc,
    out,
    mode="local",
    horizon=None,
    service=None,
    raw=None,
    kernel_candidate=False,
    *,
    stage=None,
    evidence_target=None,
):
    from kernel import write_step

    budget = step_budget(horizon)
    explicit_stage = stage
    stage = stage_contract(stage if stage is not None else doc.get("process_stage"))
    service = service or SequenceService(kernel_candidate=kernel_candidate)
    import tempfile

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=out))
    (directory / "source.json").write_text(
        raw if raw is not None else json.dumps(doc, ensure_ascii=False), encoding="utf8"
    )
    budget_info = {
        "user_limit": horizon,
        "safety_max": SAFETY_STEPS,
        "effective": budget,
    }

    def missing_input(names, *, prefix_replayed=False):
        result = {
            "directory": str(directory),
            "version": service.evidence.version,
            "stop": "needs_binding",
            "stop_reason": "needs_binding",
            "prefix_replayed": prefix_replayed,
            "unbound": sorted(names),
            "executed_actions": 0,
            "recommendations": [],
            "rollout": [],
            "process_stage": stage,
            "step_budget": budget_info,
        }
        (directory / "result.json").write_text(
            json.dumps(result, indent=2), encoding="utf8"
        )
        return result

    pending_symbols = []
    try:
        working = service.execute(doc, raw, mode=mode)
    except NeedValues as exc:
        from relation_runtime import pending_request

        draft = pending_request(doc, exc.names)
        if draft is None:
            return missing_input(exc.names)
        pending_symbols = exc.names
        working = service.execute(draft, raw, mode=mode)

    plan = None
    plan_source = None
    repaired_prefix_ops = []
    if doc.get("process_planning") == "auto":
        previous = doc.get("stage_plan")
        previous_stage = None
        if previous is not None:
            if not isinstance(previous, dict) or not previous.get("process_stage"):
                raise DesignError("stage_plan must contain a process_stage contract.")
            previous_stage = stage_contract(previous["process_stage"])
        if mode == "local" and not previous_stage:
            raise DesignError("Local process planning requires a saved stage_plan.")
        if previous_stage and (
            mode == "local"
            or not stage_observation(previous_stage, working)["complete"]
        ):
            plan = previous
            plan_source = "saved"
        else:
            from stage_planning import create_plan

            plan = create_plan(working, service.provider, mode=mode, previous=previous)
            plan_source = "provider"
        planned_stage = stage_contract(plan.get("process_stage"))
        if not planned_stage or (explicit_stage and stage != planned_stage):
            raise DesignError(
                "The saved or generated plan must match the active process stage."
            )
        stage = planned_stage
        (directory / "stage-plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf8"
        )
        working = replace(
            working,
            document={**working.document, "stage_plan": plan, "process_stage": stage},
        )
    elif stage:
        working = replace(
            working, document={**working.document, "process_stage": stage}
        )

    pending_relation = working.document.get("relation_request")
    completed_before_relation = bool(
        stage
        and pending_relation
        and not pending_symbols
        and stage_observation(stage, working)["complete"]
    )
    if stage and pending_relation and not completed_before_relation:
        from relation_runtime import RelationResolver, request_slots

        draft = working.document
        _, target, width = request_slots(draft)
        scoped = all(
            e.get("op") in stage["allowed_ops"]
            for e in draft["relation_request"]["events"]
        )
        required = set(stage.get("required_bindings", []))
        relevant = not required or bool(required.intersection((target, width)))
        if scoped and relevant:
            resolver = RelationResolver(
                working, service.evidence.model_dir, mode, service.provider
            )
            branch, audit = resolver.resolve(draft)
            (directory / "stage-relations.json").write_text(
                json.dumps(
                    {"branch": branch, "audit": audit}, ensure_ascii=False, indent=2
                ),
                encoding="utf8",
            )
            if branch["relations"]:
                linked = {
                    **doc,
                    "process_stage": stage,
                    "relations": {**doc["relations"], **branch["relations"]},
                    "bindings": {
                        k: v
                        for k, v in doc["bindings"].items()
                        if k not in branch["relations"]
                    },
                }
                if plan:
                    linked["stage_plan"] = plan
                linked.pop("relation_request", None)
                try:
                    working = service.execute(linked, mode=mode)
                except NeedValues as exc:
                    return missing_input(exc.names)
                if pending_symbols:
                    repaired_prefix_ops = [
                        e["op"] for e in draft["relation_request"]["events"]
                    ]
                pending_symbols = []
            elif not pending_symbols:
                return missing_input(branch["bindings"], prefix_replayed=True)
        if pending_symbols:
            return missing_input(pending_symbols)
    if working.shape is not None:
        write_step(working.shape, directory / "current.step")
        from local_topology import save

        save(working.shape, directory / "current.gcad", working.document)
    simplified = working.document
    initial_kernel_state = working.kernel_tokens
    (directory / "simplified.json").write_text(
        json.dumps(simplified, indent=2), encoding="utf8"
    )
    if not stage and simplified.get("relation_request"):
        from relation_runtime import predict_relation

        return predict_relation(working, service, directory, mode)
    if not stage and not simplified["history"] and simplified.get("context"):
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
    if not stage and simplified.get("mount"):
        from assembly_recommend import predict_mount

        return predict_mount(working, service, mode, directory)
    working, selected, first, trace, stop = checked_rollout(
        service, working, mode, horizon, stage=stage, evidence_target=evidence_target
    )
    if working.shape is not None and not completed_before_relation:
        if stop in ("finish", "horizon", "safety_limit", "stage_complete"):
            write_step(working.shape, directory / "predicted.step")
            from local_topology import save

            save(working.shape, directory / "predicted.gcad", working.document)
            preview(working.shape, directory / "predicted.png")
        else:
            preview(working.shape, directory / "current.png")
    result = {
        "version": service.evidence.version,
        "kernel_state": initial_kernel_state,
        "conditioning": getattr(service.policy, "state_status", "external_policy"),
        "directory": str(directory),
        "stop": stop,
        "stop_reason": {
            "finish": "assisted_finish"
            if trace and trace[-1].get("source", "local") != "local"
            else "model_finish",
            "horizon": "user_limit",
            "safety_limit": "safety_limit",
            "search_budget": "search_budget",
            "needs_binding": "needs_binding",
            "no_verified_continuation": "no_valid_continuation",
            "stage_complete": "stage_complete",
        }[stop],
        "step_budget": budget_info,
        "prefix_replayed": True,
        "executed_actions": sum(row["status"] == "executed" for row in selected),
        "process_stage": stage,
        "recommendations": first,
        "rollout": selected,
        "recovery_trace": trace,
        "volume_mm3": working.volume,
        "volume_m3": working.volume / 1000**3,
        "steps": len(simplified["history"]),
    }
    if plan:
        result.update(stage_plan_file="stage-plan.json", stage_plan_source=plan_source)
    if repaired_prefix_ops:
        result["replayed_authored_operations_after_relation_binding"] = (
            repaired_prefix_ops
        )
    if stop == "needs_binding":
        pending = (
            selected[-1]
            if selected and selected[-1]["status"] == "needs_binding"
            else trace[-1]["stage"]
        )
        result["unbound"] = pending["unbound"]
    if simplified.get("context"):
        result["context"] = simplified["context"]
        if simplified.get("design_focus"):
            result["design_focus"] = simplified["design_focus"]
        elif mode == "local" and not stage:
            from design_context import initial_advice

            result["design_decisions"] = initial_advice(simplified["context"])
    (directory / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
    return result
