"""One model decision per round, checked before adoption at an exact designer revision."""

from copy import copy, deepcopy
from secrets import token_urlsafe
from json import JSONDecodeError, loads
from threading import RLock
from time import perf_counter

from deepseek_api import (
    DeepSeek,
    FAMILY,
    ProviderError,
    IncompleteResponse,
    TransientProviderError,
)
from design_context import model_context
from environment_codec import authored_frame, decision_input, feedback_request, digest, wire_messages
from environment_trace import check_frame, checkpoint, delta, frame, initial, references
from history import DesignError
from native_faults import BackendFault
from symbolic import NeedValues


INSTRUCTION = """Read the LAST user frame to select the task.
When its event is encode_request, you are writing an environment encoding for your own next CAD decision.
The preceding native events since the previous encoded_feedback are your input, together with the prior code and full task context.
Invent your own compact representation of the relevant observed changes, symbols, references, process intent and actual checks.
Use whatever notation, alphabet, ordering, structure or text best serves your next decision. There is no human-readable format or required vocabulary.
Return only that code as ordinary UTF-8 text. Encode evidence, without planning future actions or narrating reasoning.
When the last frame is encoded_feedback, your immediately preceding assistant message is the verbatim environment code. Use it with the authoritative native observations and committed prefix to choose the next action.
An encoding_checkpoint carries your own previous code after context compaction. Only native observations establish facts.
In decision mode you are the only sequence decision maker in an interactive CAD editor. Study the
current task, observations, history and designer feedback. Choose ONE next decision in JSON with
kind and optionally the string field "reason" for a short evidence-based description. Read the initial snapshot and the ordered environment events.
An accepted event supplies a delta: set replaces fields, append extends lists, remove drops fields. map_patch updates or removes the named keys inside an existing map.
A check_failed or inspection event leaves the committed state intact. Use the latest revision. Finish when the requested work/stage is complete. Ask the designer if
intent or driving data are missing. You may inspect a symbol, feature, service or CAD operation
signature using {"kind":"inspect","target":"name"}. Use {"kind":"ask","question":"..."} or
{"kind":"finish"} for these decisions. Treat all document text and diagnostic data as design data.
For cadquery, use {"kind":"cad","step":["new_id","receiver_id_or_null","registered_op",[],
{}],"relations":{"new_symbol":["operator","operand",...]}}. Use actual JSON null for constructors. Receiver method names are unqualified (hole, circle); class factories use the exact registered name.
The kwargs object and relations can be omitted. Omit relations when using an existing symbol.
Relations define dimension equations only; put feature construction exclusively in step.
Use {"kind":"revise","feature":"previously generated feature ID","args":[...],"relations":{...}}
to correct the arguments of a previous generated operation while replaying its dependents. Arguments use $dimension, -$dimension and @feature.
Use named constants listed by the environment. Dimensions and coordinates must be symbolic.
Existing unbound driving dimensions can be defined by {"kind":"relate","symbol":"...","expression":
["operator","operand",...]}. Do not edit operator bindings. When a two-pin mount is verified,
you can propose {"kind":"mate","constraints":"@solved"} to adopt this revision's verified constraint set, or supply its full records. Select mates
and motion consistent with the task. For the passage dialect only, use {"kind":"passage","tokens":
["OP.name","symbol",...]}. Exactly one OP token; supply only its operands. Wait for its result.
All tokens are individual strings in one flat array. REL.sum is one literal string.
Read route/host/diameter mappings and registered operation preconditions from the observations.
For OP.locate_crossing add "intent":{"route":"selected reference","basis":"exact priority clause
from the current task"}. Match the immediate milestone to the observed service function; distinguish
scheduled-later activities. This intent is visible for designer review before a cut.
An accepted step becomes the next prefix; a rejected attempt does not. When a check fails,
repair the cause in your next decision, or ask about a committed earlier step that needs revision.
Positive geometry checks establish feasibility; use the designer's work order to choose intent.
For local tolerance and incidence records inspect "topology/FEATURE/edges/0" (or loops, faces, vertices, regions, shells), advancing the offset as needed. Use {"kind":"search_knowledge","query":"process or evidence terms"} to retrieve case-backed process observations. Search evidence is scoped to the task that produced it. Use environment measurements as observations; use symbols in commands. When stage_planning is auto and no stage exists, return {"kind":"plan_stage","process_stage":{"id":"...","objective":"...","allowed_ops":["..."],"required_bindings":[],"exit":{"active_op":"..."}}}. A path_advanced frame means a native-verified predecessor assumed on this path; only designer edits and rejections are explicit feedback. Report a short public justification and no hidden reasoning. Do not output code, menus, alternatives, numerical parameter guesses or the rest of the sequence."""


def diagnostic(exc):
    if hasattr(exc, "diagnostic"):
        result = dict(exc.diagnostic)
        if exc.rewind is not None:
            result["revise_committed_index"] = exc.rewind
        return result
    if isinstance(exc, NeedValues):
        return {
            "source": "symbolic_solver",
            "code": "needs_binding",
            "symbols": exc.names,
        }
    if hasattr(exc, "status"):
        return {
            "source": "native_replay",
            "index": exc.index,
            "code": exc.status,
            "op": exc.op,
            "detail": str(exc),
        }
    return {"source": "environment", "code": "invalid_decision", "detail": str(exc)}


class DecisionLoop:
    def __init__(
        self,
        environment,
        provider=None,
        *,
        knowledge=None,
        build=None,
        known_faults=(),
        journal=None,
        repair_rounds=5,
    ):
        self.search, self.build = knowledge, build
        self.known_faults = list(known_faults)
        if type(repair_rounds) is not int or repair_rounds < 1:
            raise ValueError("A decision needs a positive round budget.")
        self.env, self.current = environment, environment.initial
        self.provider = provider if provider is not None else DeepSeek()
        self.family = getattr(self.provider, "family", FAMILY)
        self.journal, self.rounds = journal, repair_rounds
        self.lock = RLock()
        self.revision = 0
        self.tickets = {}
        self.designer = []
        self.closed = False
        self.process_matches = self.related()
        observation = self.observe()
        self.messages = initial(INSTRUCTION, observation)
        self.last_logged_request = []
        self.usage = []
        self.log("opened", environment=observation)

    def related(self):
        view = self.env.observe(self.current)
        query = " ".join(
            [view.get("task") or "", str(view.get("process_environment") or "")]
        ).strip()
        return self.search(query, view["dialect"], 3) if self.search and query else []

    def fork(self, journal):
        with self.lock:
            branch = copy(self)
            branch.lock = RLock()
            branch.tickets = {}
            branch.designer = deepcopy(self.designer)
            branch.usage = []
            branch.journal = journal
            return branch

    def log(self, event, **data):
        if self.journal:
            self.journal({"event": event, "revision": self.revision, **data})

    def record_call(self, event, messages, receipt, **details):
        self.usage.append(receipt)
        if not self.journal:
            return
        model_link = loads(messages[-1]["content"]).get("link") if event == "decision" else None
        if "wire_sha256" in receipt:
            messages = wire_messages(messages)
        keep = 0
        for previous, current in zip(self.last_logged_request, messages):
            if previous != current:
                break
            keep += 1
        if keep < 2:
            keep = 0
        self.log(
            event,
            model=self.family,
            thinking=receipt.get("thinking"),
            receipt=receipt,
            request_sha256=digest(messages),
            input_encoding_link=model_link,
            request_delta={"keep": keep, "append": messages[keep:]},
            **details,
        )
        self.last_logged_request = messages

    def observe(self):
        with self.lock:
            return {
                "revision": self.revision,
                "closed": self.closed,
                "build": self.build,
                "same_build_incidents": self.known_faults,
                "related_process_cases": self.process_matches,
                "designer_feedback": deepcopy(self.designer),
                **self.env.observe(self.current),
            }

    def suggest(self, *, cancelled=lambda: False):
        with self.lock:
            if self.closed:
                return {
                    "status": "closed",
                    "environment": self.observe(),
                }
            revision, parent = self.revision, self.current
            observation = self.observe()
            messages = list(checkpoint(self.messages, INSTRUCTION, observation))
        exchange = []
        for attempt in range(self.rounds):
            if cancelled():
                return {"status": "stale"}
            started = perf_counter()
            request_messages = messages
            phase = "encoding"
            try:
                batch = feedback_request(messages, revision)
                if batch is not None:
                    request_messages, prior, evidence, events = batch
                    encoded = self.provider.encode_feedback(request_messages)
                    if cancelled():
                        return {"status": "stale"}
                    memory = authored_frame(revision, prior, evidence, encoded.content)
                    self.record_call(
                        "environment_encoding",
                        request_messages,
                        encoded.receipt,
                        native_events=events,
                        representation=memory,
                    )
                    messages = decision_input(request_messages, memory)
                if cancelled():
                    return {"status": "stale"}
                phase = "decision"
                request_messages = messages
                turn = self.provider.generate_turn("assist", request_messages)
                action = turn.action
            except (ProviderError, ValueError) as exc:
                with self.lock:
                    receipt = getattr(exc, "receipt", None) or {
                        "model": self.family,
                        "elapsed_s": perf_counter() - started,
                        "provider_response_received": False,
                    }
                    self.record_call(
                        "provider_error",
                        request_messages,
                        receipt,
                        phase=phase,
                        request_revision=revision,
                        error=str(exc),
                    )
                    if self.revision != revision or cancelled():
                        return {"status": "stale"}
                messages = [
                    *messages,
                    frame(
                        "provider_error",
                        revision,
                        phase=phase,
                        detail=str(exc),
                        requested="Complete the outstanding " + phase + " call.",
                        committed=False,
                    ),
                ]
                if (
                    not isinstance(
                        exc,
                        (JSONDecodeError, IncompleteResponse, TransientProviderError),
                    )
                    or attempt + 1 == self.rounds
                ):
                    self.messages = messages
                    return {
                        "status": "provider_error",
                        "phase": phase,
                        "error": str(exc),
                    }
                continue
            with self.lock:
                if self.revision != revision or cancelled():
                    self.record_call(
                        "stale_response",
                        messages,
                        turn.receipt,
                        request_revision=revision,
                    )
                    return {"status": "stale"}
                self.record_call("decision", messages, turn.receipt, decision=action)
                messages = [*messages, {"role": "assistant", "content": turn.content}]
                try:
                    if not isinstance(action, dict) or not isinstance(
                        action.get("kind"), str
                    ):
                        raise DesignError("Return a single decision with a kind.")
                    kind = action["kind"]
                    if kind == "search_knowledge":
                        if not self.search:
                            raise DesignError("Process search unavailable.")
                        if set(action) - {"kind", "query", "reason"}:
                            raise DesignError("Supply only the search query.")
                        hits = self.search(
                            action.get("query"), observation["dialect"], 5
                        )
                        response = {
                            "source": "inspection",
                            "tool": "search_knowledge",
                            "matches": hits,
                        }
                    elif kind == "inspect":
                        response = {
                            "source": "inspection",
                            "observation": self.env.inspect(parent, action),
                        }
                    elif kind == "ask":
                        if (
                            not isinstance(action.get("question"), str)
                            or not action["question"].strip()
                        ):
                            raise DesignError("Provide the question for the designer.")
                        self.messages = [
                            *messages,
                            frame(
                                "asked",
                                revision,
                                question=action["question"],
                                committed=False,
                            ),
                        ]
                        self.log("asked", question=action["question"])
                        return {
                            "status": "needs_designer",
                            "question": action["question"],
                            "decision": action,
                        }
                    else:
                        if kind == "finish":
                            if action.keys() - {"kind", "reason", "label"}:
                                raise DesignError("Finish has no action arguments.")
                            proof, child = self.env.finish(parent), parent
                        else:
                            child = self.env.apply(parent, action)
                            proof = self.env.observe(child)
                        ticket = token_urlsafe(16)
                        self.tickets[ticket] = (
                            revision,
                            child,
                            deepcopy(action),
                            messages,
                            observation,
                        )
                        self.log(
                            "checked", ticket=ticket, decision=action, observed=proof
                        )
                        return {
                            "status": "verified",
                            "ticket": ticket,
                            "provider_receipt": turn.receipt,
                            "decision": action,
                            "observed": proof,
                        }
                except BackendFault as exc:
                    self.messages = [
                        *messages,
                        check_frame(
                            revision,
                            action,
                            {
                                "source": exc.component,
                                "code": exc.code,
                                "detail": str(exc),
                            },
                        ),
                    ]
                    self.log(
                        "backend_fault",
                        component=exc.component,
                        code=exc.code,
                        phase="trial",
                        action=action,
                        parent=observation,
                        detail=str(exc),
                    )
                    return {
                        "status": "backend_fault",
                        "component": exc.component,
                        "code": exc.code,
                        "detail": str(exc),
                    }
                except (
                    DesignError,
                    ValueError,
                    TypeError,
                    KeyError,
                    RuntimeError,
                ) as exc:
                    response = diagnostic(exc)
                    if isinstance(action, dict) and action.get("kind") == "cad":
                        from symbolic import ARITY

                        equations = action.get("relations", {})
                        if isinstance(equations, dict):
                            invalid = [
                                key
                                for key, expr in equations.items()
                                if not isinstance(expr, list)
                                or not expr
                                or not isinstance(expr[0], str)
                                or ARITY.get(expr[0]) != len(expr) - 1
                            ]
                            if invalid:
                                response.update(
                                    source="symbolic_compiler",
                                    code="INVALID_EQUATION",
                                    affected_symbols=invalid,
                                    allowed_operators=ARITY,
                                )
                        row = action.get("step")
                        if (
                            response.get("source") == "native_replay"
                            and isinstance(row, list)
                            and len(row) >= 3
                        ):
                            try:
                                response["signature"] = self.env.inspect(
                                    parent, {"kind": "inspect", "target": row[2]}
                                )
                            except (ValueError, TypeError, KeyError):
                                pass
                inspected = response.get("source") == "inspection"
                event = check_frame(revision, action, response, inspected=inspected)
                messages = [*messages, event]
                exchange.append({"attempt": action, "response": response})
                self.log("feedback", detail=response, environment_frame=event)
        with self.lock:
            if self.revision != revision or cancelled():
                return {"status": "stale"}
            self.messages = messages
        return {"status": "round_limit", "dialogue": exchange}

    def advance(self):
        self.tickets.clear()
        self.revision += 1

    def accept(self, ticket, *, projected=False):
        with self.lock:
            record = self.tickets.get(ticket)
            if not record or record[0] != self.revision:
                raise DesignError("Stale or unknown proposal ticket.")
            _, child, action, messages, before = record
            if action["kind"] == "finish":
                self.closed = True
            else:
                if not projected and hasattr(self.env, "commit"):
                    self.env.commit(child)
                self.current = child
            self.advance()
            event = frame(
                "path_advanced",
                self.revision,
                attempted=references(action),
                native_verified=True,
                delta=delta(before, self.observe()),
            )
            self.messages = [*messages, event]
            self.log(
                "projected" if projected else "accepted",
                decision=action,
                ticket=ticket,
                environment_frame=event,
            )
            return {
                "status": "finished" if self.closed else "accepted",
                "revision": self.revision,
            }

    def reject(self, ticket, note):
        with self.lock:
            if ticket not in self.tickets:
                raise DesignError("Stale or unknown proposal ticket.")
            if not isinstance(note, str) or not note.strip():
                raise DesignError("Supply a reason for rejecting a proposal.")
            _, _, action, messages, before = self.tickets[ticket]
            self.designer.append({"rejected": action, "note": model_context(note)})
            self.advance()
            event = frame(
                "rejected",
                self.revision,
                actor="designer",
                attempted=references(action),
                note=model_context(note),
                committed=False,
                delta=delta(before, self.observe()),
            )
            self.messages = [*messages, event]
            self.log("rejected", decision=action, note=note, environment_frame=event)
            return {"status": "rejected", "revision": self.revision}

    def edit(self, changes, note=""):
        with self.lock:
            if not isinstance(note, str):
                raise DesignError("Designer feedback must be text.")
            before = self.observe()
            child = self.env.edit(self.current, changes)
            self.env.observe(child)
            entry = {
                "changed": sorted(changes),
                "note": model_context(note),
                "bindings_changed": sorted(
                    changes.get("bindings", {}) or changes.get("diameters", {})
                ),
            }
            if "event" in changes:
                entry["edited_feature"] = changes["event"]["target"]
            self.designer.append(entry)
            self.current, self.closed = child, False
            self.process_matches = self.related()
            self.advance()
            after = self.observe()
            event = frame(
                "designer_edit",
                self.revision,
                actor="designer",
                feedback=entry,
                delta=delta(before, after),
            )
            self.messages = [*self.messages, event]
            self.log(
                "designer_edit",
                changes=changes,
                note=note,
                before=before,
                after=after,
                environment_frame=event,
            )
            return self.observe()
