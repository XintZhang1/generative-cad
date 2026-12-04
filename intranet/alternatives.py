"""One model-authored encoding per observed revision, followed by independent direction proposals."""

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy

from environment_codec import digest
from .chat_types import ProviderError
from .compiler import GEOMETRY_M, Rejection
from .planning import decode_batch

DIRECTIONS = {
    "assembly": (
        "装配优先",
        "Prioritize locating, fit, serviceability and functional interfaces.",
    ),
    "process": (
        "加工优先",
        "Prioritize machining accessibility, spotfacing, datum preparation and setup.",
    ),
    "weight": (
        "轻量优先",
        "Prioritize local material reduction while preserving the drawing's functional interfaces.",
    ),
}


def first_preview(session, state, step):
    # Native calls are one transaction with respect to edit/close, even if other branches run concurrently.
    with session._lock:
        if session._closed or session.revision != state[0]:
            raise Rejection("STALE")
        return _inspect_step(session, state, step)


def _inspect_step(session, state, step):
    rev, original = state
    if "finish" in step:
        session.check_finish(step["finish"])
        return {"effect": "finish", "mesh": None, "delta_m3": None}
    checked = session.preview([step], rev)
    if checked["status"] != "checked":
        raise Rejection(checked.get("code", "STALE"), checked.get("detail", ""))
    if step["op"] in ("derive", "solve"):
        return {"effect": "relation", "mesh": None, "delta_m3": None}
    p = original.copy()
    p.append(step)
    index = p.bodies[step["id"]]
    op = step["op"]
    commands = p.commands
    stat = checked["results"][0]["native"]
    effect, delta = "add", stat["volume_m3"]
    if op in ("cut", "fuse", "common"):
        _, left, right, tol = commands[index]
        base, _ = session.geometry.inspect(commands)
        delta = stat["volume_m3"] - base[left]["volume_m3"]
        if abs(delta) <= base[left]["area_m2"] * GEOMETRY_M:
            raise Rejection(
                "NO_MATERIAL_CHANGE",
                "the operands leave the target unchanged at modelling precision",
            )
        if op != "common":
            difference = (
                ("common", left, right, tol)
                if op == "cut"
                else ("cut", right, left, tol)
            )
            commands = [*commands, difference]
            index = len(commands) - 1
        effect = {"cut": "remove", "fuse": "add", "common": "intersection"}[op]
    mesh = session.geometry.mesh(commands, index)
    return {"effect": effect, "mesh": mesh, "delta_m3": delta}


class AlternativeRound:
    def __init__(self, session, state, keys, feedback=None):
        self.session, self.state = session, state
        self.id = uuid.uuid4().hex
        self.revision = state[0]
        self.keys = list(keys)
        self.plan = session.planning_snapshot(feedback)
        self._lock = threading.RLock()
        self.cancelled = False
        self.busy = True
        self.status = {k: {"key": k, "status": "pending"} for k in keys}
        self.decisions, self.enc_receipt = {}, None
        self.attempts = {}
        self.encoding = None
        self.started, self.failed_receipts = 0, {}

    def cancel(self):
        with self._lock:
            self.cancelled = True

    def _predict(self, key, model):
        instruction = (
            DIRECTIONS[key][1]
            + " Pick a concrete next action consistent with this direction and the "
            "work order. Reuse available stock and tooling. Each new id must be different from EVERY existing body and symbol, including the final output names already bound."
        )
        if self.plan.structured and not self.plan.contract["existing_bodies"]:
            instruction = DIRECTIONS[key][1] + " Begin with the initial stock requested by the designer. The shape, dimensions and datum in the work order take precedence over this direction."
        inputs = self.plan.decisions(
            self.encoding.content, {"id": key, "intent": instruction}
        )
        with self._lock:
            if self.cancelled:
                raise Rejection("STALE")
            self.started += 1
        turn = model.generate_turn("assist", inputs)
        with self._lock:
            self.attempts[key] = {"content": turn.content, "receipt": turn.receipt}
        batch = decode_batch(turn.action, self.session.limit)
        with self._lock:
            if self.cancelled:
                raise Rejection("STALE")
        preview = first_preview(self.session, self.state, batch[0])
        return inputs, turn, batch, preview

    def run(self, model):
        try:
            with self._lock:
                if self.cancelled:
                    return
                self.started += 1
            code = model.encode_feedback(self.plan.request)
            with self._lock:
                if self.cancelled:
                    return
                self.encoding = code
                self.enc_receipt = code.receipt
            with ThreadPoolExecutor(
                max_workers=len(self.keys), thread_name_prefix="cad-direction"
            ) as pool:
                work = {pool.submit(self._predict, k, model): k for k in self.keys}
                for fut in as_completed(work):
                    key = work[fut]
                    try:
                        inputs, turn, batch, preview = fut.result()
                        with self._lock:
                            if self.cancelled:
                                continue
                            self.decisions[key] = (inputs, turn, batch)
                            self.status[key] = {
                                "key": key,
                                "status": "ready",
                                "step": batch[0],
                                "preview": preview,
                            }
                    except Exception as exc:
                        if isinstance(exc, ProviderError):
                            with self._lock:
                                self.failed_receipts[key] = exc.receipt or {}
                        self._failure(key, exc)
        except Exception as exc:
            if isinstance(exc, ProviderError):
                with self._lock:
                    self.failed_receipts["encoding"] = exc.receipt or {}
            for k in self.keys:
                self._failure(k, exc)
        finally:
            with self._lock:
                seen = {}
                for k in self.keys:
                    item = self.status[k]
                    if item["status"] != "ready":
                        continue
                    preview = item["preview"]
                    signature = digest(
                        [preview["effect"], preview["mesh"] or item["step"]]
                    )
                    if signature in seen:
                        self.status[k] = {
                            "key": k,
                            "status": "duplicate",
                            "same_as": seen[signature],
                        }
                    else:
                        seen[signature] = k
                self.busy = False

    def _failure(self, key, exc):
        code = (
            exc.code
            if isinstance(exc, Rejection)
            else "MODEL_ENDPOINT"
            if isinstance(exc, ProviderError)
            else "PREVIEW_ERROR"
        )
        detail = (
            str(exc)[:230]
            if isinstance(exc, (Rejection, ProviderError))
            else type(exc).__name__
        )
        with self._lock:
            self.status[key] = {
                "key": key,
                "status": "failed",
                "code": code,
                "detail": detail,
            }

    def activity(self):
        with self._lock:
            success = ([self.enc_receipt] if self.enc_receipt is not None else []) + [
                a["receipt"] for a in self.attempts.values()
            ]
            evidence = [*success, *self.failed_receipts.values()]
            errors = [
                row["detail"]
                for row in self.status.values()
                if row["status"] == "failed"
            ]
            ready = sum(r["status"] == "ready" for r in self.status.values())
            stage = (
                ("predicting" if self.encoding else "encoding")
                if self.busy
                else ("ready" if ready else "failed")
            )
            return {
                "stage": stage,
                "sent": self.started,
                "received": len(success),
                "verified": ready,
                "retries": sum(max(0, r.get("http_attempts", 1) - 1) for r in evidence),
                "cached_tokens": sum(
                    r.get("prompt_cache_hit_tokens", 0)
                    + r.get("truncated_encoding", {}).get("prompt_cache_hit_tokens", 0)
                    for r in evidence
                ),
                "provider_model": next(
                    (r["provider_model"] for r in success if r.get("provider_model")),
                    None,
                ),
                "error": errors[0] if errors else None,
            }

    def cards(self):
        with self._lock:
            return [dict(self.status[k]) for k in self.keys]

    def feedback(self):
        with self._lock:
            result = []
            for key, row in self.status.items():
                facts = {k: v for k, v in row.items() if k != "preview"}
                if row["status"] == "failed" and key in self.attempts:
                    facts["rejected_decision"] = self.attempts[key]["content"]
                result.append(facts)
            return result

    def confirm(self, key):
        with self._lock:
            if (
                self.cancelled
                or self.busy
                or self.status.get(key, {}).get("status") != "ready"
            ):
                raise Rejection("OPTION_NOT_AVAILABLE")
            inputs, turn, batch = self.decisions[key]
            self.cancelled = True
        receipts = [
            dict(
                t.receipt,
                base_revision=self.revision,
                evidence=self.plan.evidence,
                events=[e["event"] for e in self.plan.events],
            )
            for t in (self.encoding, turn)
        ]
        return self.session.adopt(
            self.revision,
            inputs,
            turn,
            batch,
            receipts,
            {"direction": key, "round": self.id, "alternatives": self.feedback()},
        )

    def archive(self):
        with self._lock:
            return {
                "revision": self.revision,
                "round": self.id,
                "statuses": self.feedback(),
                "attempts": deepcopy(self.attempts),
                "failed_receipts": deepcopy(self.failed_receipts),
                "encoding": None
                if self.encoding is None
                else {"content": self.encoding.content, "receipt": self.enc_receipt},
                "decisions": {
                    k: {"content": v[1].content, "receipt": v[1].receipt}
                    for k, v in self.decisions.items()
                },
            }
