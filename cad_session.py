"""One visible decision over a bounded, asynchronously verified path."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from threading import Condition, Event, Lock, Thread

from cad_decision_loop import DecisionLoop
from case_store import build_identity
from case_replay import agrees
from environment_codec import digest
from provider_worker import ProviderWorker, EpochProvider
from history import DesignError
from native_faults import BackendFault
from native_host import NativeHost


@dataclass
class Prediction:
    engine: DecisionLoop
    reply: dict
    rounds: list
    reported: bool = False


class DesignSession:
    def __init__(
        self, source, store, *, ahead=2, provider=None, host_factory=NativeHost
    ):
        if type(ahead) is not int or not 0 <= ahead <= 12:
            raise ValueError("Lookahead must be between zero and twelve steps.")
        self.store, self.depth = store, ahead + 1
        self.reference_source = deepcopy(source) if source.get("reference_work_order") else None
        build = build_identity()
        self.id = store.open(source, build)
        self.cv, self.epoch = Condition(), Event()
        self.path, self.shown = deque(), None
        self.confirmed, self.stopped = [], False
        self.terminal = None
        self.stop_lock = Lock()
        self.host = None
        try:
            self.host = host_factory(source)
            dialect = self.host.observe(self.host.initial)["dialect"]
            self.loop = DecisionLoop(
                self.host,
                provider,
                knowledge=store.search,
                build=build,
                known_faults=store.past_faults(build, dialect),
            )
            store.event(self.id, 0, "opened", {"environment": self.loop.observe()})
        except Exception as exc:
            if isinstance(exc, BackendFault):
                store.fault(
                    self.id,
                    exc.component,
                    exc.code,
                    {"phase": "open", "detail": str(exc)},
                )
            store.stop(self.id)
            if self.host:
                self.host.close()
            raise
        self.transport = ProviderWorker(self.loop.provider, store=store, session=self.id)
        self.worker = Thread(target=self._produce, name="cad-lookahead", daemon=True)
        self.worker.start()

    def _ready(self):
        if self.stopped:
            return True
        return (
            not self.loop.closed
            and len(self.path) < self.depth
            and (
                not self.path
                or self.path[-1].reply["status"] == "verified"
                and self.path[-1].reply["decision"]["kind"] != "finish"
            )
        )

    def _produce(self):
        while True:
            with self.cv:
                self.cv.wait_for(self._ready)
                if self.stopped:
                    return
                epoch = self.epoch
                tail = self.path[-1] if self.path else None
                rounds = []
                before = list(self.confirmed)
                ancestors = [digest(item.reply["ticket"]) for item in self.path]

                def journal(entry):
                    if entry["event"] == "decision":
                        rounds.append(
                            {
                                "action": entry["decision"],
                                "receipt": entry["receipt"],
                                "input_encoding_link": entry["input_encoding_link"],
                                "request_sha256": entry["request_sha256"],
                            }
                        )
                    elif entry["event"] == "environment_encoding":
                        rounds.append(
                            {
                                "environment_encoding": entry["representation"][
                                    "content"
                                ],
                                "native_events": entry["native_events"],
                                "request_sha256": entry["request_sha256"],
                                "receipt": entry["receipt"],
                            }
                        )
                    elif entry["event"] == "feedback":
                        rounds.append({"environment_feedback": entry["detail"]})
                    elif entry["event"] == "backend_fault":
                        with self.cv:
                            self.store.fault(
                                self.id,
                                entry["component"],
                                entry["code"],
                                {
                                    **entry,
                                    "confirmed": before,
                                    "origin": "lookahead",
                                    "discarded_during_execution": self.epoch
                                    is not epoch
                                    or self.stopped,
                                    "required_acceptances": ancestors,
                                    "path": branch.observe()["history"],
                                },
                            )

                branch = (tail.engine if tail else self.loop).fork(journal)
                branch.provider = EpochProvider(self.transport, epoch)
                if tail:
                    ticket = tail.reply["ticket"]
                    branch.tickets[ticket] = tail.engine.tickets[ticket]
                    branch.accept(ticket, projected=True)
            try:
                reply = branch.suggest(cancelled=epoch.is_set)
            except Exception as exc:
                reply = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            with self.cv:
                if self.stopped:
                    return
                if self.epoch is epoch:
                    self.path.append(Prediction(branch, reply, rounds))
                self.cv.notify_all()

    def _carry_dialogue(self, entry):
        self.loop.messages = entry.engine.messages
        if not entry.reported:
            self.store.event(
                self.id,
                self.loop.revision,
                "dialogue",
                {"status": entry.reply["status"], "rounds": entry.rounds},
            )
            entry.reported = True

    def next(self, wait_s=0):
        if type(wait_s) not in (float, int) or not 0 <= wait_s <= 900:
            raise ValueError("wait_s must be between zero and 900 seconds.")
        with self.cv:
            ready = bool(self.path)
            self.cv.wait_for(
                lambda: self.path or self.stopped or self.loop.closed, wait_s
            )
            if self.stopped or self.loop.closed:
                return {
                    "status": "stopped" if self.stopped else "finished",
                    "revision": self.loop.revision,
                }
            if not self.path:
                return {"status": "computing", "revision": self.loop.revision}
            entry = self.path[0]
            row = entry.reply
            if row["status"] != "verified":
                if row["status"] in {
                    "needs_designer",
                    "backend_fault",
                    "provider_error",
                    "round_limit",
                }:
                    self._carry_dialogue(entry)
                if row["status"] == "round_limit" and row.get("dialogue"):
                    return {
                        "status": "round_limit",
                        "revision": self.loop.revision,
                        "last_check": row["dialogue"][-1]["response"],
                    }
                keys = ("status", "question", "component", "code", "detail", "error")
                return {
                    **{k: row[k] for k in keys if k in row},
                    "revision": self.loop.revision,
                }
            self.shown = row["ticket"]
            return deepcopy(
                {
                    "status": "verified",
                    "revision": self.loop.revision,
                    "ticket": self.shown,
                    "decision": row["decision"],
                    "checked": row["observed"],
                    "provider_receipt": row["provider_receipt"],
                    "ready_when_requested": ready,
                }
            )

    def _current(self, ticket):
        if self.stopped or not self.path or not self.shown or self.shown != ticket:
            raise DesignError(
                "Show the current prediction before adopting or rejecting its ticket."
            )
        entry = self.path[0]
        record = entry.engine.tickets[ticket]
        if record[0] != self.loop.revision:
            raise DesignError("The prediction belongs to a different revision.")
        self.loop.tickets[ticket] = record
        return entry

    def accept(self, ticket):
        with self.cv:
            entry = self._current(ticket)
            row = entry.reply
            certificate = None
            try:
                if row["decision"]["kind"] == "finish":
                    confirmed_proof = self.host.finish(self.loop.current)
                    if not agrees(confirmed_proof, row["observed"]):
                        raise BackendFault(
                            "geometry",
                            "completion_witness_changed",
                            "The confirmed state differs from the checked finish witness.",
                        )
                    if self.reference_source:
                        from quality.work_orders import certify

                        adopted = [{"kind": "accepted", "decision": e["decision"]} for e in self.confirmed]
                        certificate = certify(self.reference_source["reference_work_order"],
                                              {"source": self.reference_source, "events": adopted}, confirmed_proof)
                result = self.loop.accept(ticket)
            except BackendFault as exc:
                self._fault(exc, "commit", row["decision"])
                raise
            self.shown = None
            self.path.popleft()
            body = {
                "decision": row["decision"],
                "accepted_ticket_digest": digest(ticket),
                "receipt": row["provider_receipt"],
                "environment_checks": row["observed"],
                "rounds": entry.rounds,
            }
            if self.loop.closed:
                proof = row["observed"]
                final = self.loop.observe()
                result["case_id"] = self.store.record_finish(
                    self.id, self.loop.revision, final, proof, body, certificate=certificate
                )
                self.store.event(self.id, self.loop.revision, "finished", body)
                result["awaiting_astra"] = self.store.stop(self.id)["awaiting_astra"]
                self.epoch.set()
            else:
                self.store.event(self.id, self.loop.revision, "accepted", body)
                self.confirmed.append({"decision": row["decision"]})
            self.cv.notify_all()
            return result

    def _fault(self, exc, phase, action):
        self.store.fault(
            self.id,
            exc.component,
            exc.code,
            {
                "phase": phase,
                "action": action,
                "confirmed": list(self.confirmed),
                "parent": self.loop.observe(),
                "detail": str(exc),
            },
        )

    def _invalidate(self):
        self.epoch.set()
        self.epoch = Event()
        self.path.clear()
        self.shown = None
        self.cv.notify_all()

    def reject(self, ticket, note):
        with self.cv:
            entry = self._current(ticket)
            row = entry.reply
            result = self.loop.reject(ticket, note)
            self._invalidate()
            self.store.event(
                self.id,
                self.loop.revision,
                "rejected",
                {"decision": row["decision"], "note": note, "rounds": entry.rounds},
            )
            self.host.discard(self.loop.current)
            return result

    def edit(self, changes, note=""):
        with self.cv:
            if self.stopped or self.loop.closed:
                raise DesignError("Open a new session after completion.")
            try:
                self.loop.edit(changes, note)
            except BackendFault as exc:
                self._fault(exc, "designer_edit", {"kind": "edit", "changes": changes})
                raise
            self._invalidate()
            body = {"changes": changes, "note": note}
            self.reference_source = None
            self.confirmed.append(body)
            self.store.event(self.id, self.loop.revision, "designer_edit", body)
            return {"status": "edited", "revision": self.loop.revision}

    def retry(self):
        with self.cv:
            if (
                self.stopped
                or self.loop.closed
                or not self.path
                or self.path[0].reply["status"]
                not in {"provider_error", "round_limit", "error"}
            ):
                raise DesignError("Retry a failed provider or decision round.")
            self._carry_dialogue(self.path[0])
            self._invalidate()
            return {"status": "computing", "revision": self.loop.revision}

    def observe(self):
        with self.cv:
            return self.loop.observe()

    def stop(self):
        with self.stop_lock:
            with self.cv:
                if self.stopped:
                    return self.terminal
                self.stopped = True
                self._invalidate()
            self.transport.close()
            self.host.close()
            self.worker.join()
            self.terminal = self.store.stop(self.id)
            return self.terminal
