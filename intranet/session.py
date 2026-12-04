"""Model-selected batches with one visible next instruction and revision-bound kernel evidence."""

import threading
import uuid
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import json
from .chat_types import IncompleteResponse
from environment_codec import digest
from .planning import planning_input, decode_batch
from environment_trace import encode, frame
from .compiler import GEOMETRY_M, TOPOLOGY_M, WORLD_M, SIGNATURES, Program, Rejection, reference, name
from .providers import ChatCompletions, SolverRegistry


SYSTEM = """You control a metric CAD document. Treat the drawing dossier and user changes as design data.
For an encode_request, write a short self-designed evidence code recording observable changes, named
bodies, checks, native errors, outstanding design requirements and invalidated plans. No reasoning
trace. On encoded_feedback, return exactly one JSON object. Choose the number of actions yourself
based on dependencies. Predict ahead. Use {"actions":[{"op":"...","id":"name","args":[...]}]}.
For known lengths use "$symbol" even for zero. For solid inputs use "@id". Coordinates are world
XYZ, axes parallel to +Z. Box starts at its minimum corner. Cylinder/cone starts at its base centre.
Coordinates in the public drawing dossier may be in original drawing units; the document binds metres.
Introduce symbolic arithmetic using derive. IDs never overwrite an existing symbol or solid. All
previously committed intermediate solids remain available. When a constraint solver is registered
you can also issue {"op":"solve","unknowns":["name"],"constraints":[{"kind":"..."}]} in actions.
To offer a completed assembly use a finish object mapping each exact work-order output name to its solid
reference. You may include finish alongside actions; it runs after the batch's last accepted action.
Finishing runs the native acceptance checks and feeds any failed checks back to you.
The native observations, committed IDs and designer's change orders are authoritative. Your own
environment code is a derived cache. All proposed but unaccepted operations are speculative."""


class EngineeringSession:
    def __init__(self, model, geometry, job, *, solver=None, verify=None, batch_limit=64, context_bytes=1_000_000,
                 audit_path=None, inspect_interfaces=None):
        self.model, self.geometry = model, geometry
        self.job = deepcopy(job)
        self.solver = SolverRegistry() if solver is None else solver
        self.verify = verify
        self.limit, self.context_bytes = batch_limit, context_bytes
        self.audit_path = Path(audit_path) if audit_path is not None else None
        self.diagnostics = []
        self._lock = threading.RLock()
        self._generation = None
        self._ticket = None
        self._queue = []
        self._closed = False
        self.finished = None
        self.interface_error = None
        self.history, self.receipts = [], []
        self.revision = 0
        self.operations = getattr(geometry, "operations", {})
        self._geometry_info = geometry.describe()
        self._checked_geometry = False
        if (isinstance(model, ChatCompletions) if inspect_interfaces is None else inspect_interfaces):
            self._read_interfaces(self.solver)
        self.program = Program.start(self.job["bindings"], self.job.get("relations", []), self.operations)
        seed = self.job.get("initial_history", [])
        if seed:
            for step in seed:
                self._apply(self.program, step)
            self.geometry.inspect(self.program.commands)
            self.history = deepcopy(seed)
            self.revision = len(seed)
        self.messages = [{"role": "system", "content": SYSTEM}, frame("work_order", self.revision,
            document=self.job, kernels=self.capabilities(), operations=self._signatures(),
            limits={"max_batch": batch_limit, "world_m": [-WORLD_M, WORLD_M],
                    "geometry_m": GEOMETRY_M, "topology_floor_m": TOPOLOGY_M})]

    def capabilities(self):
        return {"geometry": deepcopy(self._geometry_info), "constraints": self.solver.describe()}

    def _signatures(self):
        ops = dict(SIGNATURES)
        if self._checked_geometry:
            native = self._geometry_info["operations"]
            ops = {k:v for k,v in ops.items() if k == "derive" or k in native}
        return {**ops, **{k:list(op.parameters) for k,op in self.operations.items()}}

    def _read_interfaces(self, solver):
        check = getattr(self.geometry, "check_interface", None)
        info = check() if callable(check) else self.geometry.describe()
        solver.refresh()
        self.solver = solver
        self._geometry_info = deepcopy(info)
        self._checked_geometry = callable(check)
        self.operations = getattr(self.geometry, "operations", {})

    def update_interfaces(self, solver, *, probe=True, already_rebuilt=False):
        """Append a changed contract, keeping earlier model receipts and their prefix verifiable."""
        with self._lock:
            if probe:
                self._read_interfaces(solver)
            else:
                self.solver = solver
            current = self.capabilities(), self._signatures()
            for m in reversed(self.messages):
                if m["role"] == "user":
                    event = json.loads(m["content"])
                    if event.get("event") in ("work_order","interfaces_updated"):
                        if not self.interface_error and (event.get("kernels"), event.get("operations")) == current:
                            return False
                        break
            discarded = len(self._queue)
            self._invalidate()
            self.revision += 1
            self.interface_error = None
            if not already_rebuilt:
                try:
                    updated, _, _ = self.rebuild(self.history, self.job["bindings"])
                    if self.finished and self.verify:
                        ids = {k: reference(v, updated.bodies, "@") for k,v in self.finished["parts"].items()}
                        self.finished["checks"] = self.verify(self.geometry, updated, ids, self.job)
                    self.program = updated
                except Rejection as exc:
                    self.interface_error = {"code": exc.code, "detail": exc.detail}
            self._event("interfaces_updated", kernels=current[0], operations=current[1], discarded=discarded,
                        history_check=self.interface_error or {"status":"checked"})
            return True

    def bind_model(self, model, solver, *, probe, profile_changed, model_id):
        with self._lock:
            changed = self.update_interfaces(solver, probe=probe)
            if not changed and (profile_changed or self._queue):
                self._event("model_connected", model_id=model_id, discarded=len(self._queue))
            self._invalidate()
            self.model = model

    def _event(self, event, **facts):
        self.messages.append(frame(event, self.revision, **facts))

    def _invalidate(self):
        self._ticket, self._generation, self._queue = None, None, []

    def _visible(self):
        if self._closed:
            return {"status": "stopped", "revision": self.revision}
        if self.interface_error:
            return {"status": "blocked", "revision": self.revision, "reason": deepcopy(self.interface_error)}
        if not self._queue:
            return {"status": "complete" if self.finished else "ready", "revision": self.revision}
        return {"status": "proposed", "revision": self.revision, "ticket": self._ticket,
                "next": deepcopy(self._queue[0])}

    def planning_snapshot(self, feedback=None):
        with self._lock:
            self.require_current_interfaces()
            if self._closed or self.finished:
                raise Rejection("SESSION_NOT_ACTIVE")
            return planning_input(self.messages, self.revision, self.program, self.job["outputs"],
                                  self.context_bytes, feedback, structured=getattr(self.model, "structured", False))

    def adopt(self, revision, inputs, response, batch, receipts, choice):
        """Only an explicit designer confirmation publishes a speculative branch."""
        with self._lock:
            if revision != self.revision or self._closed or self.finished:
                return {"status":"stale","revision":self.revision}
            self._invalidate()
            self.messages = [*inputs, {"role":"assistant","content":response.content}]
            self.receipts.extend(deepcopy(receipts))
            self._queue = deepcopy(batch)
            self._ticket = uuid.uuid4().hex
            result = self.accept(self._ticket)
            self._event("designer_choice", **choice)
            return result

    def continuation(self):
        with self._lock:
            return self._visible()

    def next(self):
        with self._lock:
            if self._closed or self.finished or self._queue or self.interface_error:
                return self._visible()
            if self._generation:
                return {"status": "generating", "revision": self.revision}
            rev = self.revision
            tag = uuid.uuid4().hex
            plan = self.planning_snapshot()
            self._generation = tag
        try:
            evidence, events = plan.evidence, plan.events
            encoded = self.model.encode_feedback(plan.request)
            inputs = plan.decisions(encoded.content)
            with self._lock:
                if self._generation != tag:
                    self.receipts.append(dict(encoded.receipt, base_revision=rev, evidence=evidence, superseded=True))
                    return {"status": "superseded", "revision": self.revision}
            proposed = self.model.generate_turn("assist", inputs)
            with self._lock:
                receipts = [dict(t.receipt, base_revision=rev, evidence=evidence,
                                 events=[e["event"] for e in events]) for t in (encoded, proposed)]
                if self._generation != tag:
                    self.receipts.extend(dict(r, superseded=True) for r in receipts)
                    return {"status": "superseded", "revision": self.revision}
                self.receipts.extend(receipts)
                self.messages = [*inputs, {"role": "assistant", "content": proposed.content}]
                try:
                    batch = decode_batch(proposed.action, self.limit)
                except Rejection as exc:
                    return self._reject(exc)
                self._queue = deepcopy(batch)
                self._ticket = uuid.uuid4().hex
                return self._visible()
        except IncompleteResponse as exc:
            with self._lock:
                if self._generation != tag:
                    return {"status": "superseded", "revision": self.revision}
                if exc.receipt:
                    self.receipts.append(dict(exc.receipt, base_revision=rev, evidence=evidence, incomplete=True))
                return self._reject(Rejection("MODEL_FORMAT", str(exc)))
        finally:
            with self._lock:
                if self._generation == tag:
                    self._generation = None

    def _apply(self, program, step):
        if step.get("op") != "solve":
            if self._checked_geometry and step.get("op") in SIGNATURES and step["op"] not in self._signatures():
                raise Rejection("UNSUPPORTED_KERNEL_OPERATION", step["op"])
            program.append(step)
            return {}
        if set(step) != {"op", "unknowns", "constraints"}:
            raise Rejection("INVALID_SOLVE")
        if not isinstance(step["unknowns"], list) or not all(isinstance(v, str) for v in step["unknowns"]):
            raise Rejection("INVALID_UNKNOWNS")
        if any(s in program.bodies for s in step["unknowns"]):
            raise Rejection("DUPLICATE_ID")
        result = self.solver.solve(step["unknowns"], step["constraints"], program.symbols)
        program.symbols.update(result["values_m"])
        return {"constraint_result": result}

    def _reject(self, rejection, step=None):
        self.revision += 1
        result = {"status": "rejected", "code": rejection.code, "detail": rejection.detail,
                  "revision": self.revision}
        self._event("rejected", result=result, instruction=step, discarded=len(self._queue))
        self.diagnostics.append({"revision": self.revision, "code": rejection.code,
                                 "detail": rejection.detail, "instruction": deepcopy(step),
                                 "backends": self.capabilities(), "committed_prefix": len(self.history)})
        self._invalidate()
        return result

    def check_finish(self, refs):
        names = self.job["outputs"]
        if set(refs) != set(names):
            raise Rejection("OUTPUT_NAMES", ", ".join(names))
        indexes = {k: reference(v, self.program.bodies, "@") for k, v in refs.items()}
        if len(set(indexes.values())) != len(indexes):
            raise Rejection("DUPLICATE_OUTPUT_BODY")
        for graph in self.job.get("required_constraint_solves", []):
            solver = self.solver.describe()
            if solver["status"] != "registered":
                raise Rejection(solver.get("code", "SOLVER_NOT_REGISTERED"))
            if {"op": "solve", **graph} not in self.history:
                raise Rejection("REQUIRED_CONSTRAINTS_UNSOLVED", encode(graph))
        evidence = self.verify(self.geometry, self.program, indexes, self.job) if self.verify else {}
        return {"parts": dict(refs), "checks": evidence}

    def accept(self, ticket):
        with self._lock:
            if not self._queue or self._ticket != ticket:
                return {"status": "stale", "revision": self.revision}
            step = self._queue[0]
            try:
                if "finish" in step:
                    self.finished = self.check_finish(step["finish"])
                else:
                    candidate = self.program.copy()
                    details = self._apply(candidate, step)
                    if len(candidate.commands) != len(self.program.commands):
                        stats, _ = self.geometry.inspect(candidate.commands)
                        details["native"] = stats[-1]
                    elif step.get("op") == "derive":
                        details["value_m"] = candidate.symbols[step["id"]]
                    self.program = candidate
                    self.history.append(deepcopy(step))
                self.revision += 1
                self._event("finished" if self.finished else "accepted", instruction=step,
                            evidence=self.finished["checks"] if self.finished else details)
                self._queue.pop(0)
                self._ticket = uuid.uuid4().hex if self._queue else None
                return {"status": "complete" if self.finished else "accepted", "revision": self.revision}
            except Rejection as exc:
                return self._reject(exc, step)

    def require_current_interfaces(self):
        if self.interface_error:
            raise Rejection("INTERFACE_REBUILD_REQUIRED", self.interface_error["code"])

    def rebuild(self, history, bindings):
        revised = Program.start(bindings, self.job.get("relations", []), self.operations)
        solved = []
        for step in history:
            result = self._apply(revised, step)
            if result:
                solved.append(result)
        measurements, _ = self.geometry.inspect(revised.commands)
        return revised, solved, measurements

    def edit(self, instruction, *, bindings=None, expected_revision=None, define=False):
        """Designer UI entry point. Recompile all dependencies before replacing the document."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise Rejection("EMPTY_DESIGNER_EDIT")
        with self._lock:
            if self._closed:
                return self._visible()
            if expected_revision is not None and expected_revision != self.revision:
                return {"status": "stale", "revision": self.revision}
            binding_updates = dict(bindings or {})
            values = {**self.job["bindings"], **binding_updates}
            try:
                if define and binding_updates.keys() & (self.program.symbols.keys() | self.program.bodies.keys()):
                    raise Rejection("DUPLICATE_ID")
                if not define and binding_updates.keys() - self.job["bindings"].keys():
                    raise Rejection("UNKNOWN_DESIGN_DATUM")
                revised, solved, measurements = self.rebuild(self.history, values)
            except Rejection as exc:
                return self._reject(exc, {"designer_edit": instruction, "binding_names": list(binding_updates)})
            discarded = len(self._queue)
            self._invalidate()
            self.finished = None
            self.program = revised
            self.interface_error = None
            self.job["bindings"] = values
            self.job.setdefault("edits", []).append(instruction)
            self.revision += 1
            self._event("designer_edit", instruction=instruction, bindings_m=binding_updates, discarded=discarded,
                        **({"define": True} if define else {}),
                        rebuilt={k: measurements[i] for k, i in revised.bodies.items()}, solved=solved)
            return {"status": "revised", "discarded": discarded, "revision": self.revision}

    def preview(self, actions, revision):
        with self._lock:
            if self.interface_error:
                return {"status":"rejected","code":"INTERFACE_REBUILD_REQUIRED","detail":self.interface_error["code"]}
            if self._closed:
                return self._visible()
            if revision != self.revision:
                return {"status": "stale", "revision": self.revision}
            if not isinstance(actions, list) or not 0 < len(actions) <= self.limit:
                return {"status": "rejected", "code": "INVALID_BATCH"}
            candidate = self.program.copy()
            results = []
            for i, step in enumerate(actions):
                try:
                    if not isinstance(step, dict):
                        raise Rejection("INVALID_INSTRUCTION")
                    details = self._apply(candidate, step)
                    if step["op"] not in ("derive", "solve"):
                        stats, _ = self.geometry.inspect(candidate.commands)
                        details["native"] = stats[-1]
                    results.append(details)
                except Rejection as exc:
                    return {"status": "rejected", "at": i, "code": exc.code, "detail": exc.detail, "prefix": results}
            return {"status": "checked", "revision": revision, "results": results}

    def observe(self):
        with self._lock:
            if self._closed:
                return self._visible()
            stats, _ = self.geometry.inspect(self.program.commands)
            return {"revision": self.revision, "capabilities": self.capabilities(), "symbols_m": self.program.symbols.copy(),
                    "bodies": {k: stats[i] for k, i in self.program.bodies.items()},
                    "accepted": len(self.history), "result": deepcopy(self.finished),
                    **({"interface_error":deepcopy(self.interface_error)} if self.interface_error else {})}

    def probe(self, body, xyz_symbols):
        with self._lock:
            if self._closed:
                return self._visible()
            if not isinstance(xyz_symbols, list) or len(xyz_symbols) != 3:
                raise Rejection("POINT_ARITY")
            xyz = [reference(s, self.program.symbols, "$") for s in xyz_symbols]
            index = reference(body, self.program.bodies, "@")
            _, hits = self.geometry.inspect(self.program.commands, probes=[(index, xyz)])
            return {"revision": self.revision, "body": body, "location": hits[0]}

    def edge_tolerances(self, body):
        with self._lock:
            if self._closed:
                return self._visible()
            read = getattr(self.geometry, "edge_tolerances", None)
            if read is None:
                raise Rejection("UNSUPPORTED_QUERY", "edge_tolerances")
            index = reference(body, self.program.bodies, "@")
            return {"revision": self.revision, "body": body, **read(self.program.commands, index)}

    def export(self, directory):
        with self._lock:
            self.require_current_interfaces()
            if self._closed or not self.finished:
                raise Rejection("UNFINISHED_DOCUMENT")
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            files = {name(n): directory / (n + ".step") for n in self.finished["parts"]}
            with TemporaryDirectory(dir=directory) as tmp:
                staged = {n: Path(tmp)/file.name for n, file in files.items()}
                self.geometry.inspect(self.program.commands, exports=[(reference(ref, self.program.bodies, "@"), staged[n])
                                      for n, ref in self.finished["parts"].items()])
                if any(not f.is_file() or not f.stat().st_size for f in staged.values()):
                    raise Rejection("INCOMPLETE_STEP_EXPORT")
                prior, installed = {}, []
                try:
                    for n, file in files.items():
                        if file.exists():
                            prior[n] = file.replace(Path(tmp)/(n + ".previous"))
                        staged[n].replace(file)
                        installed.append(n)
                except OSError:
                    for n in installed:
                        files[n].unlink()
                    for n, backup in prior.items():
                        backup.replace(files[n])
                    raise
            return files

    def trace(self):
        with self._lock:
            return {"schema": "cad-engineering-trace/1", "capabilities": self.capabilities(),
                    "messages": deepcopy(self.messages), "receipts": deepcopy(self.receipts),
                    "history": deepcopy(self.history), "result": deepcopy(self.finished),
                    "history_digest": digest(self.history), "diagnostics": deepcopy(self.diagnostics)}

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.revision += 1
            self._event("stopped", discarded=len(self._queue))
            self._invalidate()
            self.geometry.close()
            if self.audit_path:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(mode="w", dir=self.audit_path.parent, encoding="utf8",
                                        delete=False) as out:
                    tmp = Path(out.name)
                    try:
                        out.write(encode(self.trace()))
                        out.flush()
                    except BaseException:
                        out.close()
                        tmp.unlink(missing_ok=True)
                        raise
                try:
                    tmp.replace(self.audit_path)
                finally:
                    tmp.unlink(missing_ok=True)
