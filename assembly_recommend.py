"""Task-conditioned modeling and mating proposals for two-pin planar mounts."""

import json
import numpy as np
import cadquery as cq

from assembly_constraints import InterfaceError, propose_mates, selected_pair
from cad_sequence import DIALECT, ReplayError, context as operation_context, replay
from design_context import desired_motion, judge_mates, text_context
from history import DesignError
from local_topology import GEOMETRIC_MM, MM_PER_M
from symbolic import NeedValues, value


def length_mm(doc, ref):
    if not isinstance(ref, str) or not ref.startswith(("$", "-$")):
        raise DesignError("Mount lengths must reference symbols")
    name = ref.split("$", 1)[1]
    if doc.get("quantities", {}).get(name, "length") != "length":
        raise DesignError("A mount length needs a length symbol")
    return value(doc, ref) * (MM_PER_M if doc.get("units") == "m" else 1)


def required_travel(doc, mount):
    distance = (
        length_mm(doc, mount["required_travel"]) if "required_travel" in mount else 0
    )
    if distance < 0:
        raise DesignError("Required travel must be nonnegative")
    return distance


def alternatives(doc, mount):
    active = doc.get("result") or doc["history"][-1]["id"]
    yield "existing", []
    if active != mount.get("layout"):
        return
    ids = {s["id"] for s in doc["history"]}

    def step(tag, on, op, args):
        name = "mount_" + tag
        while name in ids:
            name += "_"
        ids.add(name)
        return {"id": name, "on": on, "op": op, "args": args}

    points = step("points", active, "pushPoints", [mount["points"]])
    yield (
        "round_bores",
        [points, step("bores", points["id"], "hole", [mount["diameter"]])],
    )
    slot = step(
        "slots", points["id"], "slot2D", [mount["slot_length"], mount["diameter"]]
    )
    yield "parallel_slots", [points, slot, step("cut", slot["id"], "cutThruAll", [])]


def extend(doc, events):
    if not events:
        return doc
    return {**doc, "history": [*doc["history"], *events], "result": events[-1]["id"]}


def accept_mount(doc, branch):
    candidate = extend(doc, branch["events"])
    accepted = {**candidate, "assembly_constraints": branch["constraints"]}
    if branch.get("chosen_motion") in ("fixed", "slide"):
        accepted["assembly_choice"] = {
            "context": text_context(doc),
            "motion": branch["chosen_motion"],
        }
    return accepted


def recommendations(current, mode="local", provider=None, evidence=None):
    doc = current.document
    mount = doc["mount"]
    explicit = mount.get("motion", "from_context")
    motion, reviewer = desired_motion(
        text_context(doc), explicit, mount.get("datum_names", ())
    )
    chosen = doc.get("assembly_choice", {})
    if (
        motion == "unspecified"
        and chosen.get("context") == text_context(doc)
        and chosen.get("motion") in ("fixed", "slide")
    ):
        motion, reviewer = chosen["motion"], "selected_candidate"
    declared_travel = required_travel(doc, mount) if motion == "slide" else None
    parent = {
        k: doc[k]
        for k in ("dialect", "units", "bindings", "relations", "quantities")
        if k in doc
    }
    frame_source = {**parent, "history": mount["frame_history"]}
    frame_shape = replay(frame_source).construction_shape
    if frame_shape is None or current.construction_shape is None:
        raise InterfaceError("Choose a solid for each side of the mounting interface")
    frame = cq.Shape.cast(frame_shape)
    fixed = selected_pair(frame, mount["frame_face"], mount["frame_axis"])
    pin = length_mm(doc, mount["pin_diameter"])
    lock = length_mm(doc, mount["lock_offset"]) if "lock_offset" in mount else None
    rows, shapes = [], {}
    factors = evidence.factors() if evidence is not None else {}
    for name, events in alternatives(doc, mount):
        row = {
            "op": name,
            "events": events,
            "status": "no_interface",
            "score": 0,
            "candidate": None,
        }
        proposed = extend(doc, events)
        row["modelability"] = factors.get(
            DIALECT + ":" + operation_context(proposed["history"]), 1.0
        )
        rows.append(row)
        try:
            tested = replay(proposed) if events else current
            body = cq.Shape.cast(tested.construction_shape)
            part = selected_pair(
                body, mount["part_face"], mount["part_axis"], moving=True
            )
            proof, placed = propose_mates(
                frame, fixed, body, part, pin, lock, mount.get("lock_offset")
            )
        except NeedValues as exc:
            row.update(status="needs_binding", unbound=exc.names)
            continue
        except ReplayError as exc:
            row.update(status="operation_failed", reason=str(exc))
            if evidence is not None:
                row["incident"] = evidence.record(proposed, exc)
                evidence.wake()
            continue
        except InterfaceError as exc:
            row["reason"] = str(exc)
            continue
        row.update(proof)
        row["native_verified"] = True
        shapes[name] = (tested, placed)
    ratings = {}
    if mode != "local" and shapes:
        inferred, ratings = judge_mates(provider, mode, doc, explicit, rows)
        for item in ratings.values():
            item["supported_intent"] = inferred
        reviewer = "DeepSeek-V4.1-Flash/" + mode
    for row in rows:
        name = row["op"]
        if name not in shapes:
            continue
        if name in ratings:
            row["semantic_judgement"] = ratings[name]
        natural = "slide" if row["profile"] == "slots" else "fixed"
        if motion not in ("unspecified", natural):
            row.update(
                status="motion_conflict", task_reason="本方案的试装运动与任务要求不符。"
            )
            continue
        if natural == "slide":
            try:
                minimum = (
                    declared_travel
                    if declared_travel is not None
                    else required_travel(doc, mount)
                )
            except NeedValues as exc:
                row.update(status="needs_binding", unbound=exc.names)
                continue
            except DesignError as exc:
                row.update(status="invalid_requirement", reason=str(exc))
                continue
            if np.ptp(row["travel_interval_m"]) * MM_PER_M + GEOMETRIC_MM < minimum:
                row.update(
                    status="motion_conflict",
                    task_reason="两个槽的共同行程小于所需调位行程。",
                )
                continue
        if motion == "unspecified":
            reason = "此接口可安装，请指定是否需要在紧固前连续调位。"
        elif natural == "fixed":
            reason = "配合面和两处圆孔共同定位，试装位置确定。"
        elif row["pose_dof"] == 0:
            reason = "长槽支持试装调位，已用给定的位置符号锁定。"
        else:
            reason = "两处销槽约束保留沿基准方向的一个平移自由度。"
        row.update(
            task_reason=reason,
            score=1 if motion == "unspecified" else 2,
            status="needs_intent" if motion == "unspecified" else "verified",
            candidate={
                "kind": "mount",
                "events": row["events"],
                "constraints": row["constraints"],
            },
        )
        if motion == "unspecified":
            row["candidate"]["chosen_motion"] = natural
    priorities = {"preferred": 0, "plausible": 1, "low": 2}
    rows.sort(
        key=lambda r: (
            -r["score"],
            not r.get("native_verified", False),
            priorities.get(r.get("semantic_judgement", {}).get("priority"), 1),
            -r["modelability"],
            len(r["events"]),
        )
    )
    return motion, reviewer, rows, shapes, frame


def predict_mount(current, service, mode, directory):
    from assembly_view import render_assembly
    from kernel import write_step
    from local_topology import save

    try:
        motion, reviewer, rows, shapes, frame = recommendations(
            current, mode, service.provider, service.evidence
        )
    except (NeedValues, InterfaceError, ReplayError) as exc:
        result = {
            "kind": "assembly",
            "context": text_context(current.document),
            "directory": str(directory),
            "version": service.evidence.version,
            "stop": "needs_binding"
            if isinstance(exc, NeedValues)
            else "unsupported_interface",
            "reason": str(exc),
            "recommendations": [],
        }
        if isinstance(exc, NeedValues):
            result["unbound"] = exc.names
        (directory / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return result
    top = rows[0]
    stop = "needs_intent" if top["status"] == "needs_intent" else "no_verified_assembly"
    unbound = sorted({key for r in rows for key in r.get("unbound", [])})
    if stop == "no_verified_assembly" and unbound:
        stop = "needs_binding"
    if top["status"] == "verified":
        stop = "verified_assembly"
        tested, placed = shapes[top["op"]]
        accepted = accept_mount(current.document, top["candidate"])
        (directory / "accepted.json").write_text(
            json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf8"
        )
        save(tested.shape, directory / "predicted.gcad", accepted)
        write_step(tested.shape, directory / "predicted.step")
        render_assembly(
            frame,
            placed,
            top["seat_in_frame"],
            current.document.get("scene"),
            directory,
            service.evidence.model_dir,
        )
    result = {
        "kind": "assembly",
        "context": text_context(current.document),
        "motion": motion,
        "reviewer": reviewer,
        "recommendations": rows,
        "stop": stop,
        "directory": str(directory),
        "version": service.evidence.version,
    }
    if stop == "needs_binding":
        result["unbound"] = unbound
    (directory / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return result
