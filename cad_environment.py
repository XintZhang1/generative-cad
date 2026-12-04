"""The CAD environment compiles a model's decisions and observes their effects."""

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from inspect import signature
import json
import math

import cadquery as cq
from native_faults import component
from local_topology import GEOMETRIC_M, TOPOLOGICAL_M, LIMIT_M

from drawing_compiler import DrawingCompiler, DrawingPlan, evaluate, require_passed
from cad_observations import (
    feature_facts,
    mount_observation,
    shape_facts,
    symbol_table,
    traction_check,
)
from cad_sequence import (
    CATALOG,
    canonical,
    geometry,
    replay,
    symbolic_view,
)
from history import DesignError
from design_context import model_context
from process_stage import stage_contract, stage_identity, stage_observation
from scene_arguments import material_witnesses
from scene_brief import prepare_brief
from cad_compiler import compile_proposal, constants, extend_dimensions
from symbolic import ARITY, NeedValues


@dataclass
class CadState:
    document: dict
    task: str
    execution: object
    missing: tuple
    drawing_plan: DrawingPlan

    @cached_property
    def symbols(self):
        return symbol_table(self.document)

    @cached_property
    def bore(self):
        from cad_bore_check import through_bore

        return through_bore(self, self.document.get("through_bore"))

    @cached_property
    def drawing_checks(self):
        return evaluate(self.drawing_plan, self)

    @cached_property
    def reference_sources(self):
        from relation_runtime import observe_source

        output = []
        for spec in self.document.get("symbol_sources", []):
            try:
                output.append(observe_source(self.document, spec))
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                output.append(
                    {
                        "role": spec.get("role") if isinstance(spec, dict) else None,
                        "observed": "unresolved",
                        "detail": str(exc),
                    }
                )
        return output

    @cached_property
    def cae(self):
        with component("cae"):
            return traction_check(self.execution, self.document.get("cae_setup"))

    @cached_property
    def assembly(self):
        if "mount" not in self.document:
            return {"status": "not_configured"}
        return mount_observation(self.execution, self.document["mount"])

    @cached_property
    def kernel(self):
        if self.execution is None:
            return {"status": "needs_binding", "needs": self.missing, "tokens": []}
        return {
            **shape_facts(self.execution.construction_shape),
            "tokens": self.execution.kernel_tokens,
        }

    def stage_progress(self):
        stage = self.document.get("process_stage")
        if stage and self.execution is not None:
            return stage_observation(stage, self.execution)
        return {"complete": False, "unbound": self.missing} if stage else None

    def with_plan(self, plan, explicit):
        stage = stage_contract(plan["process_stage"])
        if stage is None or (
            explicit is not None and stage_identity(explicit) != stage_identity(stage)
        ):
            raise DesignError(
                "The process plan must match the explicitly requested stage."
            )
        metadata = {
            "stage_plan": plan,
            "process_stage": explicit if explicit is not None else stage,
        }
        execution = self.execution
        if execution is not None:
            execution = replace(execution, document={**execution.document, **metadata})
        return replace(
            self, document={**self.document, **metadata}, execution=execution
        )


def fields(action, required, optional=()):
    allowed = required | set(optional) | {"kind", "reason", "label"}
    extra = sorted(action.keys() - allowed)
    missing = sorted(required - action.keys())
    if extra or missing:
        raise DesignError(
            f"Decision fields: missing={missing}; unexpected={extra}; allowed={sorted(allowed)}."
        )


def matching_mates(proposed, verified):
    if not isinstance(proposed, list) or not isinstance(verified, list):
        return False
    return sorted(json.dumps(row, sort_keys=True) for row in proposed) == sorted(
        json.dumps(row, sort_keys=True) for row in verified
    )


class CadEnvironment:
    def __init__(self, document):
        self.drawing_compiler = DrawingCompiler()
        self.initial = self.load(document)
        history = canonical(self.initial.document)["history"]
        self.anchor = self.initial.document.get("result") or (
            history[-1]["id"] if history else None
        )
        self.start = len(history)
        self.anchored = (
            self.initial.execution is not None and self.initial.execution.volume > 0
        )

    def load(self, document):
        authored, task = prepare_brief(canonical(document, keep_edits=True))
        plan = self.drawing_compiler.compile(authored)
        stage_contract(authored.get("process_stage"))
        try:
            execution = replay(authored)
        except NeedValues as exc:
            return CadState(authored, task, None, tuple(exc.names), plan)
        return CadState(authored, task, execution, (), plan)

    def observe(self, state):
        doc = state.document
        simplified = canonical(doc)
        active = simplified.get("result") or (simplified["history"][-1]["id"] if simplified["history"] else None)
        tokens = state.kernel["tokens"]
        if state.kernel.get("valid") is False:
            from native_faults import BackendFault

            raise BackendFault(
                "geometry", "invalid_brep", "Native replay returned an invalid shape."
            )
        _, aliases = symbolic_view(simplified, with_aliases=True)
        mount = doc.get("mount", {})
        return {
            "dialect": doc["dialect"],
            "task": state.task,
            "coordinate_policy_m": {
                "range": [-LIMIT_M, LIMIT_M],
                "geometric": GEOMETRIC_M,
                "topological": TOPOLOGICAL_M,
            },
            "history": simplified["history"],
            "active": active,
            **(state.drawing_plan.describe(next((f for f in reversed(simplified["history"]) if f["id"] == active), None))
               if state.drawing_plan.checks else {}),
            "symbols": state.symbols,
            "kernel_symbol_aliases": aliases,
            "constants": constants(doc),
            "relation_operators": ARITY,
            "reference_measurements": state.reference_sources,
            "process_environment": {
                k: [model_context(v) for v in vs]
                for k, vs in doc.get("process_environment", {}).items()
                if isinstance(vs, list) and all(isinstance(v, str) for v in vs)
            },
            "operation_parameters": {
                "hole": {
                    "diameter": "bore diameter",
                    "depth": "optional depth; omitted makes a through cut",
                },
                "circle": {"radius": "ring radius; produces a pending wire"},
                "cutThruAll": {
                    "arguments": "none for a straight through cut",
                    "input": "closed pending wires",
                },
                "extrude": {
                    "until": "distance, face or limit; combines material by default"
                },
            },
            "operations_by_receiver": {k: sorted(v) for k, v in CATALOG.items()},
            "kernel": state.kernel,
            "through_bore": state.bore,
            **state.drawing_checks,
            "sketch_solver": [
                t for t in tokens if t.startswith(("SOLVER.", "CONSTRAINT."))
            ],
            "mount_inputs": {
                k: v
                for k, v in mount.items()
                if k
                in {
                    "motion",
                    "datum_names",
                    "layout",
                    "points",
                    "diameter",
                    "slot_length",
                    "pin_diameter",
                    "lock_offset",
                    "required_travel",
                    "part_face",
                    "frame_face",
                }
            },
            "assembly": state.assembly,
            "mate_vocabulary": {
                "MatePlanes": {"refs": ["part.seat", "frame.seat"], "sense": "opposed"},
                "Coaxial": {"refs": ["part.boreA", "frame.axisA"]},
                "AlignBaseline": {
                    "refs": ["part.A_to_B", "frame.A_to_B"],
                    "sense": "same",
                },
                "PinOnSlotCenterline": {
                    "references": "frame.axisA to part.slotA, or frame.axisB to part.slotB"
                },
                "LimitTravel": {
                    "refs": [
                        "part.slotA.ends",
                        "part.slotB.ends",
                        "frame.axisA",
                        "frame.axisB",
                    ]
                },
                "LockAlongDatum": {
                    "refs": ["part.midpoint", "frame.midpoint"],
                    "value": "operator lock symbol",
                },
            }
            if mount
            else {},
            "authored_edits": [
                event for event in doc["history"] if event["op"] == "edit"
            ],
            "committed_mates": doc.get("assembly_constraints", []),
            "cae": state.cae,
            "cae_inputs_si": doc.get("cae_setup"),
            "stage": doc.get("process_stage"),
            "stage_planning": doc.get("process_planning"),
            "stage_progress": state.stage_progress(),
            "relation_focus": doc.get("stage_plan", {}).get("relation_focus"),
            "drafted_feature": doc.get("relation_request"),
        }

    def inspect(self, state, action):
        fields(action, {"target"})
        target = action["target"]
        if not isinstance(target, str):
            raise DesignError("Inspect a feature, symbol or registered operation.")
        if target.startswith("topology/"):
            from cad_observations import topology_page

            return topology_page(state.execution, target)
        if target in state.symbols:
            return state.symbols[target]
        for owner, ops in CATALOG.items():
            if target not in ops:
                continue
            if target == "localTolerance":
                return {"signature": "localTolerance(distance: length)"}
            if "." in target:
                cls, method = target.split(".")
                fn = getattr(getattr(cq, cls), method)
            elif owner == "construct":
                fn = getattr(cq, target)
            else:
                fn = getattr(getattr(cq, owner), target)
            try:
                return {
                    "operation": target,
                    "receiver": owner,
                    "signature": str(signature(fn)),
                }
            except (ValueError, TypeError):
                return {
                    "operation": target,
                    "receiver": owner,
                    "signature": "unavailable",
                }
        if not state.execution or target not in state.execution.objects:
            from cad_compiler import CommandError
            raise CommandError("CAD_UNBOUND_RECEIVER", "Inspect a committed feature or repair its failed construction.",
                               receiver=target, available_receivers=[r["id"] for r in canonical(state.document)["history"]])
        return feature_facts(state.execution, target)

    def apply(self, state, action):
        doc = state.document
        kind = action["kind"]
        if kind == "plan_stage":
            fields(action, {"process_stage"})
            if doc.get("process_planning") != "auto" or doc.get("process_stage"):
                raise DesignError(
                    "A new plan requires an open automatic planning request."
                )
            stage = stage_contract(action["process_stage"])
            if not stage or not set(stage.get("required_bindings", [])) <= set(
                state.symbols
            ):
                raise DesignError("Stage prerequisites must use declared dimensions.")
            if (
                stage["exit"].get("active_op")
                and stage["exit"]["active_op"] not in stage["allowed_ops"]
            ):
                raise DesignError("The exit operation must be allowed in this stage.")
            return state.with_plan({"process_stage": stage}, None)
        if doc.get("process_planning") == "auto" and not doc.get("process_stage"):
            raise DesignError("Plan the requested process stage before modelling.")
        if kind == "cad":
            fields(action, {"step"}, {"relations"})
            row = action["step"]
            if not isinstance(row, list) or len(row) not in (4, 5):
                raise DesignError(
                    "Use [id, receiver or null, operation, args, optional kwargs]."
                )
            stage = doc.get("process_stage")
            if stage and row[2] not in stage["allowed_ops"]:
                raise DesignError("Operation outside the active process stage.")
            candidate = compile_proposal(
                doc,
                {
                    "steps": [row],
                    "relations": action.get("relations", {}),
                    "free": [],
                    "result": row[0],
                },
                incremental=True,
            )
        elif kind == "revise":
            fields(action, {"feature", "args"}, {"kwargs", "relations"})
            history = canonical(doc)["history"]
            index = next(
                (i for i, e in enumerate(history) if e["id"] == action["feature"]), -1
            )
            if index < self.start:
                raise DesignError(
                    "Revise only an operation generated since the designer's prefix."
                )
            event = history[index]
            prefix = {**doc, "history": history[:index]}
            prefix.pop("result", None)
            proposal = {
                "steps": [
                    [
                        event["id"],
                        event.get("on"),
                        event["op"],
                        action["args"],
                        action.get("kwargs", {}),
                    ]
                ],
                "relations": action.get("relations", {}),
                "free": [],
                "result": event["id"],
            }
            compiled = compile_proposal(prefix, proposal, incremental=True)
            revised = compiled["history"][-1]
            candidate = {
                **doc,
                **{k: compiled[k] for k in ("bindings", "relations", "quantities")},
                "history": [
                    *doc["history"],
                    {
                        "op": "edit",
                        "target": event["id"],
                        "args": revised.get("args", []),
                        "kwargs": revised.get("kwargs", {}),
                    },
                ],
            }
        elif kind == "relate":
            fields(action, {"symbol", "expression"})
            name = action["symbol"]
            if (
                not isinstance(name, str)
                or name not in doc["bindings"]
                or doc["bindings"][name] is not None
                or name in doc["relations"]
            ):
                raise DesignError(
                    "Only a declared unbound driving symbol may be related."
                )
            candidate = deepcopy(doc)
            declared = candidate.setdefault("quantities", {}).pop(name, None)
            del candidate["bindings"][name]
            types, _, _ = extend_dimensions(candidate, [], {name: action["expression"]})
            if declared and types[name] != declared:
                raise DesignError("Equation changes the requested quantity type.")
        elif kind == "mate":
            fields(action, {"constraints"})
            if state.assembly["status"] != "verified":
                raise DesignError("The current interface must be solved and verified before committing mates.")
            solved = state.assembly["constraints"]
            proposed = solved if action["constraints"] == "@solved" else action["constraints"]
            if not matching_mates(proposed, solved):
                raise DesignError('Use the actual constraint records for this interface or the revision-local reference "@solved".')
            candidate = {**doc, "assembly_constraints": deepcopy(proposed)}
            if candidate == doc:
                raise DesignError("These constraints are already committed.")
        else:
            raise DesignError("Use cad, relate, mate, inspect, ask or finish.")
        child = self.load(candidate)
        if kind in {"cad", "revise"} and child.missing:
            raise NeedValues(list(child.missing))
        if kind == "relate" and child.symbols[name]["state"] == "invalid":
            raise DesignError(child.symbols[name]["error"])
        return child

    def finish(self, state):
        reference = {}
        if "source_transition" in state.document:
            from source_history import compare_target
            from drawing_compiler import DrawingError

            proof = compare_target(state.document["source_transition"], state.execution.construction_shape if state.execution else None)
            if proof["status"] != "verified":
                raise DrawingError("HISTORY_REFERENCE_MISMATCH", "/source_transition",
                                   "The proposed transition differs from the author's saved successor solid.", observed=proof)
            reference["history_reference"] = proof
        if "step_stock" in state.document:
            from source_stock import compare_target
            from drawing_compiler import DrawingError

            proof = compare_target(state.document["step_stock"], state.execution.construction_shape if state.execution else None)
            if proof["status"] != "verified":
                raise DrawingError("STEP_REFERENCE_MISMATCH", "/step_stock",
                                   "The complete solid differs from the original engineering part.", observed=proof)
            reference["step_reference"] = proof
        if state.document.get("process_planning") == "auto" and not state.document.get(
            "process_stage"
        ):
            raise DesignError("The requested process stage has not been planned.")
        if state.missing:
            raise NeedValues(list(state.missing))
        if state.execution is None or not state.execution.document["history"]:
            raise DesignError("An empty CAD history cannot complete the task.")
        stage = state.stage_progress()
        if stage and not stage["complete"]:
            raise DesignError("Unmet process-stage exit conditions: " + str(stage))
        if state.cae.get("required") and state.cae["status"] != "within_limit":
            raise DesignError("Required nominal traction check: " + state.cae["status"])
        if state.bore["status"] not in {"not_configured", "verified"}:
            raise DesignError(
                "Declared through-bore requirement is unmet: " + str(state.bore)
            )
        require_passed(state.drawing_checks)
        if "mount" in state.document:
            proof = state.assembly
            if (
                proof["status"] != "verified"
                or not proof["required_travel_met"]
                or not matching_mates(
                    state.document.get("assembly_constraints"), proof.get("constraints")
                )
            ):
                raise DesignError(
                    "The declared mounting interface needs verified, committed mates and travel."
                )
        if any(
            t in state.kernel["tokens"]
            for t in ("SOLVER.CADQUERY.FAILED", "SOLVER.CADQUERY.UNSOLVED")
        ):
            raise DesignError("Sketch constraints have not solved successfully.")
        if not stage and state.execution.construction_shape is None:
            raise DesignError(
                "The task has no measured geometry or explicit completed stage."
            )
        anchored = self.anchored or (
            self.initial.execution is None
            and self.anchor is not None
            and geometry(state.execution.objects[self.anchor])[1] > 0
        )
        if anchored and (not stage or state.execution.volume > 0):
            result = state.execution
            active = (
                result.document.get("result") or result.document["history"][-1]["id"]
            )
            witnesses = material_witnesses(
                result.document["history"], self.start, self.anchor, active
            )
            body = (
                cq.Shape.cast(result.construction_shape) if result.volume > 0 else None
            )
            for ref in witnesses if body else ():
                raw, volume = geometry(result.objects[ref])
                if volume > 0:
                    obj = cq.Shape.cast(raw)
                    if obj.isSame(body) or any(
                        s.Volume() > 0 for s in obj.intersect(body).Solids()
                    ):
                        break
            else:
                raise DesignError(
                    "The active result must retain material from the supplied body."
                )
        return {
            "geometry": {
                "valid": state.kernel.get("valid") is True,
                "active": state.execution.document.get("result")
                or state.execution.document["history"][-1]["id"],
                "solids": state.kernel.get("solids", 0),
            },
            "stage": stage,
            "cae": state.cae,
            "assembly": state.assembly,
            "through_bore": state.bore,
            **state.drawing_checks,
            **reference,
        }

    def edit(self, state, changes):
        if (
            not isinstance(changes, dict)
            or not changes
            or set(changes) - {"bindings", "context", "cae_setup", "event"}
        ):
            raise DesignError("Edit bindings, context, a feature or the CAE setup.")
        doc = deepcopy(state.document)
        bindings = changes.get("bindings", {})
        if not isinstance(bindings, dict) or any(
            k not in doc["bindings"]
            or k in doc["relations"]
            or type(v) not in (float, int)
            or not math.isfinite(v)
            for k, v in bindings.items()
        ):
            raise DesignError("Edit existing independent symbols with finite values.")
        doc["bindings"].update(bindings)
        for key in ("context", "cae_setup"):
            if key in changes:
                doc[key] = changes[key]
        if "event" in changes:
            edit = changes["event"]
            if not isinstance(edit, dict) or edit.get("op") != "edit":
                raise DesignError(
                    "A designer feature edit must identify an existing target."
                )
            doc["history"].append(edit)
        child = self.load(doc)
        child.cae
        return child
