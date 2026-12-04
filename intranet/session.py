"""Model-selected batches with one visible next instruction and revision-bound kernel evidence."""

import threading
import uuid
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import json
from .chat_types import IncompleteResponse
from environment_codec import authored_frame, decision_input, digest, feedback_request
from environment_trace import encode, frame
from .compiler import GEOMETRY_M, TOPOLOGY_M, WORLD_M, SIGNATURES, Program, Rejection, reference, name
from .providers import SolverRegistry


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
                 audit_path=None):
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
        self.history, self.receipts = [], []
        self.revision = 0
        self.operations = getattr(geometry, "operations", {})
        self.program = Program.start(self.job["bindings"], self.job.get("relations", []), self.operations)
        signatures = {**SIGNATURES, **{k: list(op.parameters) for k, op in self.operations.items()}}
        self.messages = [{"role": "system", "content": SYSTEM}, frame("work_order", 0,
            document=self.job, kernels=self.capabilities(), operations=signatures,
            limits={"max_batch": batch_limit, "world_m": [-WORLD_M, WORLD_M],
                    "geometry_m": GEOMETRY_M, "topology_floor_m": TOPOLOGY_M})]

    def capabilities(self):
        return {"geometry": self.geometry.describe(), "constraints": self.solver.describe()}

    def _event(self, event, **facts):
        self.messages.append(frame(event, self.revision, **facts))

    def _invalidate(self):
        self._ticket, self._generation, self._queue = None, None, []

    def _visible(self):
        if self._closed:
            return {"status": "stopped", "revision": self.revision}
        if not self._queue:
            return {"status": "complete" if self.finished else "ready", "revision": self.revision}
        return {"status": "proposed", "revision": self.revision, "ticket": self._ticket,
                "next": deepcopy(self._queue[0])}

    def next(self):
        with self._lock:
            if self._closed or self.finished or self._queue:
                return self._visible()
            if self._generation:
                return {"status": "generating", "revision": self.revision}
            rev = self.revision
            tag = uuid.uuid4().hex
            self._generation = tag
            req, parent, evidence, events = feedback_request(list(self.messages), rev)
            req[-1] = frame("encode_request", rev, parent=parent, evidence=evidence,
                            batch=[e["event"] for e in events],
                            task="Encode only the observed changes since the last encoding, including designer edits, actual commitments and failures, in your own compact representation.")
            contract = {"symbols_already_bound": sorted(self.program.symbols), "existing_bodies": sorted(self.program.bodies),
                        "required_outputs": list(self.job["outputs"])}
        try:
            if sum(len(m["content"].encode()) for m in req) > self.context_bytes:
                raise Rejection("CONTEXT_BUDGET", "increase the site budget or open a new project checkpoint")
            encoded = self.model.encode_feedback(req)
            memory = authored_frame(rev, parent, evidence, encoded.content)
            inputs = decision_input(req, memory)
            control = json.loads(inputs[-1]["content"])
            control.update(contract, task="Choose the next batch or submit the exact required outputs for independent verification.")
            inputs[-1] = {"role": "user", "content": encode(control)}
            if sum(len(m["content"].encode()) for m in inputs) > self.context_bytes:
                raise Rejection("CONTEXT_BUDGET", "decision plus authored encoding exceeds site budget")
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
                payload = proposed.action
                try:
                    encode(payload)
                except (ValueError, TypeError, RecursionError):
                    return self._reject(Rejection("INVALID_BATCH", "expected finite JSON values"))
                if not isinstance(payload, dict) or payload.keys() - {"actions", "finish"}:
                    return self._reject(Rejection("INVALID_BATCH", f"1..{self.limit} instructions or a finish mapping"))
                batch = payload.get("actions", [])
                if (not isinstance(batch, list) or len(batch) > self.limit or
                    not all(isinstance(s, dict) and "op" in s and "finish" not in s for s in batch)):
                    return self._reject(Rejection("INVALID_BATCH", "actions must be modelling instructions"))
                if "finish" in payload:
                    if not isinstance(payload["finish"], dict):
                        return self._reject(Rejection("INVALID_FINISH", "expected output name to body reference mapping"))
                    batch = [*batch, {"finish": payload["finish"]}]
                if not batch:
                    return self._reject(Rejection("INVALID_BATCH", "empty batch"))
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

    def accept(self, ticket):
        with self._lock:
            if not self._queue or self._ticket != ticket:
                return {"status": "stale", "revision": self.revision}
            step = self._queue[0]
            try:
                if "finish" in step:
                    refs = step["finish"]
                    names = self.job["outputs"]
                    if set(refs) != set(names):
                        raise Rejection("OUTPUT_NAMES", ", ".join(names))
                    indexes = {k: reference(v, self.program.bodies, "@") for k, v in refs.items()}
                    if len(set(indexes.values())) != len(indexes):
                        raise Rejection("DUPLICATE_OUTPUT_BODY")
                    for graph in self.job.get("required_constraint_solves", []):
                        if self.solver.describe()["status"] == "not_registered":
                            raise Rejection("SOLVER_NOT_REGISTERED")
                        if {"op": "solve", **graph} not in self.history:
                            raise Rejection("REQUIRED_CONSTRAINTS_UNSOLVED", encode(graph))
                    evidence = self.verify(self.geometry, self.program, indexes, self.job) if self.verify else {}
                    self.finished = {"parts": dict(refs), "checks": evidence}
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

    def edit(self, instruction, *, bindings=None, expected_revision=None):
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
                if binding_updates.keys() - self.job["bindings"].keys():
                    raise Rejection("UNKNOWN_DESIGN_DATUM")
                revised = Program.start(values, self.job.get("relations", []), self.operations)
                solved = []
                for step in self.history:
                    details = self._apply(revised, step)
                    if details:
                        solved.append(details)
                measurements, _ = self.geometry.inspect(revised.commands)
            except Rejection as exc:
                return self._reject(exc, {"designer_edit": instruction, "binding_names": list(binding_updates)})
            discarded = len(self._queue)
            self._invalidate()
            self.finished = None
            self.program = revised
            self.job["bindings"] = values
            self.job.setdefault("edits", []).append(instruction)
            self.revision += 1
            self._event("designer_edit", instruction=instruction, bindings_m=binding_updates, discarded=discarded,
                        rebuilt={k: measurements[i] for k, i in revised.bodies.items()}, solved=solved)
            return {"status": "revised", "discarded": discarded, "revision": self.revision}

    def preview(self, actions, revision):
        with self._lock:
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
                    "accepted": len(self.history), "result": deepcopy(self.finished)}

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
