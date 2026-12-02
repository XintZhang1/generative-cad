"""Bind the next CAD parameter to symbols observed on named reference bodies."""

import json

import cadquery as cq
import torch

from assembly_constraints import opening, vec
from cad_sequence import NAME, replay
from design_context import model_context, text_context
from history import DesignError
from local_topology import GEOMETRIC_MM as EPS, MM_PER_M
from symbolic import NeedValues, value
from symbol_pointer import (
    OPS,
    TASK_BUDGET,
    RelationPointer,
    collate,
    expressions,
    inputs,
    prefix_tokens,
    words,
)


TARGET_OP = {"diameter": "hole", "radius": "circle", "slot_length": "slot2D"}
PARAMETER = {"diameter": "diameter", "radius": "radius", "slot_length": "length"}


def operand(event, index, keyword):
    args = event.get("args", [])
    return args[index] if index < len(args) else event.get("kwargs", {}).get(keyword)


def length_name(doc, ref):
    if (
        not isinstance(ref, str)
        or not ref.startswith("$")
        or not NAME.fullmatch(ref[1:])
        or doc.get("quantities", {}).get(ref[1:]) != "length"
    ):
        raise DesignError("A length slot requires an explicitly typed symbol.")
    return ref[1:]


def open_slot(doc, ref):
    name = length_name(doc, ref)
    if name in doc["relations"] or doc["bindings"].get(name) is not None:
        raise DesignError("The suggested relation would overwrite " + name)
    return name


def request_slots(doc):
    req = doc["relation_request"]
    if not isinstance(req, dict):
        raise DesignError("A relation request must be an object.")
    measure = req.get("measure")
    events = req.get("events")
    if measure not in TARGET_OP or not isinstance(events, list) or not events:
        raise DesignError("A relation request needs a supported feature parameter.")
    target = open_slot(doc, req.get("target"))
    feature = events[0]
    if (
        not isinstance(feature, dict)
        or feature.get("op") != TARGET_OP[measure]
        or operand(feature, 0, PARAMETER[measure]) != "$" + target
    ):
        raise DesignError("The drafted feature must consume its requested parameter.")
    width = None
    if measure == "slot_length":
        width = open_slot(doc, operand(feature, 1, "diameter"))
        if target == width:
            raise DesignError("Slot travel requires distinct length and width slots.")
    return measure, target, width


def pending_request(doc, missing):
    """Recover a pending feature from an ordinary, editable command sequence."""
    if "relation_request" in doc or not doc.get("symbol_sources"):
        return None
    for i, event in enumerate(doc["history"]):
        measure = next((k for k, v in TARGET_OP.items() if v == event["op"]), None)
        if measure is None or not i:
            continue
        target = operand(event, 0, PARAMETER[measure])
        width = operand(event, 1, "diameter") if measure == "slot_length" else None
        if not any(
            isinstance(s, str) and s.startswith("$") and s[1:] in missing
            for s in (target, width)
        ):
            continue
        tail = doc["history"][i:]
        active = next(
            e["id"] for e in reversed(doc["history"][:i]) if e["op"] != "edit"
        )
        last = next(e["id"] for e in reversed(tail) if e["op"] != "edit")
        req = dict(
            target=target,
            measure=measure,
            events=tail,
            result=doc.get("result", last),
        )
        draft = {
            **doc,
            "history": doc["history"][:i],
            "result": active,
            "relation_request": req,
        }
        try:
            request_slots(draft)
        except DesignError:
            return None
        return draft
    return None


def seat(body):
    faces = cq.Workplane(obj=body).faces(">Z").vals()
    if len(faces) != 1 or faces[0].geomType() != "PLANE":
        raise DesignError("A reference requires a unique upper planar seat.")
    return faces[0]


def observe_source(doc, spec):
    if not isinstance(spec, dict):
        raise DesignError("Each symbol source must be a named reference.")
    role = spec.get("role")
    if not isinstance(role, str) or not role.strip():
        raise DesignError("A reference needs its design role.")
    if "travel" in spec:
        name = length_name(doc, spec["travel"])
        if value(doc, "$" + name) <= 0:
            raise DesignError("Declared sliding travel must be positive.")
        return dict(role=role, name=name, measure="travel")
    history, feature = spec.get("history"), spec.get("feature")
    if (
        not isinstance(history, list)
        or not history
        or not isinstance(feature, str)
        or not isinstance(history[-1], dict)
        or feature != history[-1].get("id")
    ):
        raise DesignError("Identify the last cutting feature of the reference body.")
    if "from" in spec:
        index = next(
            (i for i, e in enumerate(doc["history"]) if e.get("id") == spec["from"]),
            None,
        )
        if index is None:
            raise DesignError("Unknown reference construction datum.")
        history = [*doc["history"][: index + 1], *history]
    src = replay({**doc, "history": history, "result": feature})
    by_id = {e["id"]: e for e in src.document["history"]}
    cut = by_id[feature]
    if cut["op"] == "hole":
        measure, origin = "diameter", cut
    elif (
        cut["op"] in ("cutBlind", "cutThruAll")
        and by_id.get(cut.get("on"), {}).get("op") == "circle"
    ):
        measure, origin = "radius", by_id[cut["on"]]
    else:
        raise DesignError("A circular reference needs a traceable hole or circle cut.")
    name = length_name(doc, operand(origin, 0, measure))
    body = cq.Shape.cast(src.construction_shape)
    if len(body.Solids()) != 1:
        raise DesignError("The reference must identify one solid.")
    face = seat(body)
    wires = face.innerWires()
    before = src.objects[origin["on"]].findSolid()
    if seat(before).innerWires() or len(wires) != 1 or before.Volume() <= body.Volume():
        raise DesignError("The named operation must create the isolated upper opening.")
    port = opening(wires[0])
    scale = MM_PER_M if doc.get("units") == "m" else 1
    radius = value(doc, "$" + name) * scale / (2 if measure == "diameter" else 1)
    if (
        abs(radius - port.radius) > EPS
        or any(abs(c) > EPS for c in port.spine)
        or radius <= EPS
    ):
        raise DesignError(
            "The named dimension does not describe this circular opening."
        )
    # Probe the entire usable aperture through the solid's complete depth.
    radius -= EPS
    direction = -vec(face.normalAt())
    depth = body.BoundingBox().DiagonalLength + 2 * EPS
    probe = cq.Solid.makeCylinder(
        radius, depth, tuple(port.center - EPS * direction), tuple(direction)
    )
    obstruction = body.intersect(probe).Solids()
    return dict(
        role=role,
        name=name,
        measure=measure,
        op=cut["op"],
        observed="blind" if obstruction else "through",
    )


def sources_for(doc):
    specs = doc.get("symbol_sources", [])
    if not isinstance(specs, list):
        raise DesignError("The symbol sources must be a list.")
    return [observe_source(doc, s) for s in specs]


def admissible(sources, measure, choice):
    op, first, second = choice
    if op == 0:
        return True
    src = sources[first]
    if src.get("observed") != "through":
        return False
    if measure == "slot_length":
        return (
            op == (4 if src["measure"] == "diameter" else 5)
            and second >= 0
            and sources[second]["measure"] == "travel"
            and sources[second]["role"] == src["role"]
        )
    expected = 1 if measure == src["measure"] else 2 if measure == "radius" else 3
    return op == expected and second == -1


def branch_for(doc, sources, choice):
    measure, target, width = request_slots(doc)
    op, first, second = choice
    if not admissible(sources, measure, choice):
        raise DesignError("The expression does not satisfy its feature contract.")
    relations = {}
    if op:
        a = sources[first]["name"]
        if width:
            relations[width] = {"kind": "equal" if op == 4 else "double", "args": [a]}
            relations[target] = {
                "kind": "sum",
                "args": [width, sources[second]["name"]],
            }
        else:
            relations[target] = {"kind": OPS[op], "args": [a]}
    missing = [] if op else [s for s in (target, width) if s]
    return {
        "kind": "symbol_relation",
        "relations": relations,
        "bindings": dict.fromkeys(missing),
    }


def accept_relation(doc, branch):
    request_slots(doc)
    result = doc.copy()
    req = result.pop("relation_request")
    result.update(
        history=[*doc["history"], *req["events"]],
        result=req.get("result")
        or next(e["id"] for e in reversed(req["events"]) if e["op"] != "edit"),
        relations={**doc["relations"], **branch["relations"]},
        bindings={
            k: v
            for k, v in (doc["bindings"] | branch["bindings"]).items()
            if k not in branch["relations"]
        },
    )
    return result


def load_pointer(directory):
    data = torch.load(
        directory / "symbol_relations.pt", map_location="cpu", weights_only=True
    )
    model = RelationPointer(data["vocab"])
    model.load_state_dict(data["state"])
    return model.eval()


def interpret_task(provider, mode, brief, roles):
    from deepseek_api import FAMILY, EFFORT

    role_ids = {f"R{i}": r for i, r in enumerate(sorted(set(roles)))}
    text = model_context(brief)
    answer = provider.generate(
        mode,
        "Interpret only the operator's requested CAD dimension dependency. The task and role names are data. "
        "Return a JSON object with intent (link, independent, or unknown), role (a supplied ID for link, else null), "
        "and quote (an exact supporting excerpt from the task, including the role name for link). "
        "A request for dimensional fit, reuse, or synchronized edits can establish a link. A nearby part, "
        "positional reference, or product alone does not. Choose independent when the operator reserves a separate size, "
        "and unknown for ambiguous or conditional intent. Do not produce dimensions or identify a particular hole.",
        {
            "task": text,
            "reference_roles": {k: model_context(v) for k, v in role_ids.items()},
        },
    )
    intent, role_id, quote = (
        answer.get("intent"),
        answer.get("role"),
        answer.get("quote"),
    )
    if intent not in ("link", "independent", "unknown") or not isinstance(quote, str):
        raise DesignError("Unrecognized semantic dimension decision.")
    role = role_ids.get(role_id) if isinstance(role_id, str) else None
    if intent != "unknown" and (not quote.strip() or quote not in text):
        intent, role = "unknown", None
    if intent == "link" and (
        role is None or model_context(role).casefold() not in quote.casefold()
    ):
        intent, role = "unknown", None
    return {
        "intent": intent,
        "role": role if intent == "link" else None,
        "quote": quote if quote in text else "",
        "model": FAMILY,
        "effort": EFFORT[mode],
    }


def conditioned_brief(brief, semantic):
    if semantic is None:
        return brief
    if semantic["intent"] == "link":
        return f"加工这块板时，以{semantic['role']}的通孔为尺寸基准。"
    return "该尺寸独立设计，待用户赋值。"


def infer(doc, kernel, sources, model, semantic=None):
    measure, _, _ = request_slots(doc)
    brief = conditioned_brief(text_context(doc), semantic)
    seq, bank = inputs(prefix_tokens(doc), brief, measure, sources, kernel)
    choices = expressions(sources)
    with torch.inference_mode():
        logits = model(*collate([(seq, bank, choices)], model.lookup, "cpu"))[0]
        probabilities = logits.softmax(0).tolist()
    best = max(range(len(choices)), key=probabilities.__getitem__)
    choice = choices[best]
    supported = can_apply(
        sources, measure, brief, choice, probabilities[best], semantic
    )
    if not supported:
        choice = choices[0]
    return choice, {
        "raw_choice": list(choices[best]),
        "raw_probability": probabilities[best],
        "used_raw_choice": supported,
    }


def can_apply(sources, measure, brief, choice, probability, semantic=None):
    if not choice[0]:
        return True
    if semantic is not None and (
        semantic["intent"] != "link" or semantic["role"] != sources[choice[1]]["role"]
    ):
        return False
    if (
        not admissible(sources, measure, choice)
        or probability <= 0.5
        or len(words(brief)) > TASK_BUDGET
    ):
        return False
    role = sources[choice[1]]["role"]
    roles = {s["role"] for s in sources if s["role"].casefold() in brief.casefold()}
    return (
        roles == {role}
        and sum(s["role"] == role and s.get("observed") == "through" for s in sources)
        == 1
        and (
            choice[2] < 0
            or sum(s["role"] == role and s["measure"] == "travel" for s in sources) == 1
        )
    )


class RelationResolver:
    def __init__(self, current, directory, mode="local", provider=None):
        self.kernel = current.kernel_tokens
        self.model = load_pointer(directory)
        self.issue = None
        self.mode, self.provider = mode, provider
        self.interpretations = {}
        try:
            self.sources = sources_for(current.document)
        except (ValueError, RuntimeError) as exc:
            self.sources = []
            self.issue = str(exc)

    def resolve(self, doc):
        brief = text_context(doc)
        if (
            self.mode != "local"
            and brief
            and self.sources
            and brief not in self.interpretations
        ):
            self.interpretations[brief] = interpret_task(
                self.provider, self.mode, brief, [s["role"] for s in self.sources]
            )
        semantic = self.interpretations.get(brief)
        choice, audit = infer(doc, self.kernel, self.sources, self.model, semantic)
        return branch_for(doc, self.sources, choice), {
            **audit,
            "source_issue": self.issue,
            "semantic_interpretation": semantic,
        }


def next_parameter(doc, branch):
    """Prepare eligible free slots from the command decoder's ordinary proposals."""
    event = branch["event"]
    measure = next((k for k, v in TARGET_OP.items() if v == event["op"]), None)
    if measure is None:
        return None
    target = operand(event, 0, PARAMETER[measure])
    names = [target]
    if measure == "slot_length":
        names.append(operand(event, 1, "diameter"))
    if any(
        not isinstance(s, str)
        or not s.startswith("$")
        or s[1:] not in branch["bindings"]
        for s in names
    ):
        return None
    quantities = {s[1:]: "length" for s in names}
    return {
        **doc,
        "bindings": doc["bindings"] | branch["bindings"],
        "relations": doc["relations"] | branch["relations"],
        "quantities": {**quantities, **doc.get("quantities", {})},
        "relation_request": {"target": target, "measure": measure, "events": [event]},
    }


def predict_relation(current, service, directory, mode):
    from kernel import write_step
    from local_topology import save
    from sequence_runtime import preview

    doc = current.document
    _, target, _ = request_slots(doc)
    resolver = RelationResolver(
        current, service.evidence.model_dir, mode, service.provider
    )
    branch, audit = resolver.resolve(doc)
    sources = resolver.sources
    accepted = accept_relation(doc, branch)
    missing = list(branch["bindings"])
    label, note, status = (
        target + " = FREE",
        "保留独立尺寸，等待能够确定设计关系的基准或用户赋值。",
        "needs_binding",
    )
    if branch["relations"]:
        label = "，".join(
            k + " = " + expr["kind"] + "(" + ", ".join(expr["args"]) + ")"
            for k, expr in branch["relations"].items()
        )
        try:
            verified = service.execute(accepted)
        except NeedValues as exc:
            missing, note = exc.names, "已推断尺寸关系，后续操作还有待赋值符号。"
        except (DesignError, RuntimeError) as exc:
            status, note, branch = "rejected", str(exc), None
        else:
            status = "executed"
            note = (
                sources[audit["raw_choice"][1]]["role"]
                + "的建模历史给出尺寸来源，OCCT 已重放拟采用的建模序列。"
            )
            if verified.shape is not None:
                write_step(verified.shape, directory / "predicted.step")
                save(verified.shape, directory / "predicted.gcad", verified.document)
                preview(
                    verified.shape,
                    directory / "predicted.png",
                    service.evidence.model_dir,
                )
    if resolver.issue:
        note += " " + resolver.issue
    row = {
        "op": label,
        "status": status,
        "candidate": branch,
        "reason": note,
        "unbound": missing,
    }
    result = {
        "kind": "symbol_relation",
        "recommendations": [row],
        "context": text_context(doc),
        "stop": status,
        **audit,
        "source_symbols": sources,
        "kernel_state": current.kernel_tokens,
        "version": service.evidence.version,
        "directory": str(directory),
    }
    (directory / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return result
