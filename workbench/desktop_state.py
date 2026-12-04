"""Designer-owned project, alternative previews and portable session persistence."""

import json
import os
import threading
import uuid
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from environment_codec import digest, wire_messages
from intranet.alternatives import AlternativeRound, DIRECTIONS, first_preview
from intranet.chat_types import ProviderError, ProviderTurn
from intranet.compiler import Rejection, name
from intranet.providers import ChatCompletions, SolverRegistry
from intranet.session import EngineeringSession
from .flange import verify_interface

HERE = Path(__file__).resolve().parent
OPS = {
    "cut": "切除",
    "fuse": "融合",
    "common": "求交",
    "cylinder": "圆柱",
    "cone": "圆锥",
    "box": "长方体",
    "derive": "符号关系",
    "solve": "约束求解",
}
PUBLIC_MODES = {"replay": "案例回放", "local": "内网模型", "deepseek": "DeepSeek Flash"}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temp.write_text(
            json.dumps(
                data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ),
            encoding="utf8",
        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class ArchivedModel:
    def __init__(self, archive):
        rows = [archive["encoding"], *archive["decisions"].values()]
        self.responses = {r["receipt"]["wire_sha256"]: r for r in rows}

    def _read(self, messages, encoding):
        row = self.responses.get(digest(wire_messages(messages)))
        if row is None:
            raise ProviderError(
                "案例仅收录了原工况的三条预测。请连接内网模型生成新方案。"
            )
        return ProviderTurn(
            None if encoding else json.loads(row["content"]),
            row["content"],
            dict(row["receipt"], replayed=True),
        )

    def encode_feedback(self, messages):
        return self._read(messages, True)

    def generate_turn(self, task, messages):
        return self._read(messages, False)


def model_for(config, secret):
    mode = config.get("mode", "replay")
    if mode == "replay":
        return ArchivedModel(
            json.loads((HERE / "example-directions.json").read_bytes())
        )
    if mode == "deepseek":
        from deepseek_api import DeepSeek

        return DeepSeek(api_key=secret or None)
    if mode != "local":
        raise Rejection("UNKNOWN_MODEL_PROFILE")
    return ChatCompletions(
        config.get("base_url", ""),
        config.get("model", ""),
        api_key=secret or os.getenv("CAD_MODEL_API_KEY"),
        thinking_control=config.get("thinking_control", "server"),
    )


def job_from(data):
    if not isinstance(data, dict):
        raise Rejection("INVALID_PROJECT")
    if data.get("schema") == "cad-engineering-trace/1":
        job = deepcopy(json.loads(data["messages"][1]["content"])["document"])
        for m in data["messages"]:
            if m["role"] == "user":
                event = json.loads(m["content"])
                if event.get("event") == "designer_edit":
                    job["bindings"].update(event.get("bindings_m", {}))
                    job.setdefault("edits", []).append(event["instruction"])
        job["initial_history"] = data["history"]
        job["presentation"] = {
            "roots": [
                x.removeprefix("@")
                for x in (data.get("result") or {}).get("parts", {}).values()
            ]
        }
        data = job
    if (
        data.get("units", "m") != "m"
        or not isinstance(data.get("bindings"), dict)
        or not isinstance(data.get("outputs"), list)
        or not data["outputs"]
    ):
        raise Rejection(
            "INVALID_PROJECT",
            "工单需要米制 bindings 与 outputs，或使用已保存的工程文件。",
        )
    if not all(isinstance(k, str) for k in data["outputs"]):
        raise Rejection("INVALID_PROJECT")
    return deepcopy(data)


class Workbench:
    def __init__(
        self,
        geometry_factory,
        storage,
        *,
        solver=None,
        verification=None,
        provider_factory=model_for,
        default_config=None,
    ):
        self.factory, self.storage, self.solver, self.provider_factory = (
            geometry_factory,
            Path(storage),
            solver if solver is not None else SolverRegistry(),
            provider_factory,
        )
        self.lock = threading.RLock()
        self.verification = verification
        self.config = dict(default_config or {"mode": "replay"})
        settings = self.storage / "model.json"
        if settings.is_file():
            self.config.update(json.loads(settings.read_bytes()))
        self.secret = None
        self.round = None
        self.log = []
        self.project_id = ""
        self.session = None
        self.next_card = None
        self.scene_cache = {}
        saved = self.storage / "project.json"
        self.restore_notice = None
        payload = json.loads(saved.read_bytes()) if saved.exists() else None
        try:
            self.open(
                payload if payload is not None else self.example(), save=payload is None
            )
        except Rejection as exc:
            if payload is None or not (
                exc.code.startswith("SOLVER_")
                or exc.code
                in {
                    "UNSUPPORTED_CONSTRAINT",
                    "CONSTRAINTS_UNSOLVED",
                    "UNCERTIFIED_SOLUTION",
                    "UNDERCONSTRAINED",
                    "UNSUPPORTED_KERNEL_OPERATION",
                }
            ):
                raise
            recovery = self.storage / ("recovery-" + digest(payload)[:16] + ".cadproj")
            atomic_json(recovery, payload)
            self.open(self.example(), save=False)
            self.restore_notice = {"code": exc.code, "file": str(recovery)}

    @staticmethod
    def example():
        return json.loads((HERE / "example.json").read_bytes())

    def open(self, data, *, save=True):
        with self.lock:
            saved = isinstance(data, dict) and data.get("schema") == "cad-workbench/1"
            job = job_from(data["job"] if saved else data)
            g = self.factory()
            try:
                model = self.provider_factory(self.config, self.secret)
                verify = self.verification
                if verify is None and job.get("initial_history") == self.example().get(
                    "initial_history"
                ):
                    verify = verify_interface
                archived = isinstance(model, ArchivedModel)
                bound_solver = SolverRegistry() if archived else self.solver
                new = EngineeringSession(
                    model,
                    g,
                    job,
                    solver=bound_solver,
                    verify=verify,
                    inspect_interfaces=not archived,
                )
                if saved:
                    trace = data["trace"]
                    if digest(trace["history"]) != trace["history_digest"]:
                        raise Rejection("HISTORY_DIGEST_MISMATCH")
                    prog, _, _ = new.rebuild(trace["history"], job["bindings"])
                    new.program, new.history = prog, deepcopy(trace["history"])
                    new.messages, new.receipts = (
                        deepcopy(trace["messages"]),
                        deepcopy(trace["receipts"]),
                    )
                    new.revision = data["revision"]
                    new.diagnostics = deepcopy(trace.get("diagnostics", []))
                    new.finished = deepcopy(trace["result"])
                    if new.finished and verify:
                        ids = {
                            k: prog.bodies[v.removeprefix("@")]
                            for k, v in new.finished["parts"].items()
                        }
                        new.finished["checks"] = verify(g, prog, ids, job)
                    if not new.finished and data.get("pending"):
                        from intranet.planning import decode_batch

                        remaining = deepcopy(data["pending"])
                        last = remaining[-1]
                        payload = {
                            "actions": remaining[:-1] if "finish" in last else remaining
                        }
                        if "finish" in last:
                            payload["finish"] = last["finish"]
                        new._queue = decode_batch(payload, new.limit)
                        new._ticket = uuid.uuid4().hex
                    if not archived:
                        if new.update_interfaces(
                            bound_solver, probe=False, already_rebuilt=True
                        ):
                            save = True
            except BaseException:
                g.close()
                raise
            if self.round:
                self.round.cancel()
            if self.session:
                self.session.close()
            self.session = new
            self.restore_notice = None
            self.project_id = uuid.uuid4().hex
            self.round, self.next_card = None, None
            self.log = list(data.get("rounds", [])) if saved else []
            self.scene_cache = {}
            p = job.get("presentation", {})
            self.roots = list(
                data["roots"]
                if saved
                else p.get("roots", self._infer_roots(new.history))
            )
            if any(k not in new.program.bodies for k in self.roots):
                self.roots = self._infer_roots(new.history)
            self._continuation()
            if save:
                self._save()
            return self.state()

    @staticmethod
    def _infer_roots(history):
        roots = []
        for step in history:
            if step["op"] not in ("derive", "solve"):
                used = {
                    v[1:]
                    for v in step["args"]
                    if isinstance(v, str) and v.startswith("@")
                }
                roots = [k for k in roots if k not in used] + [step["id"]]
        return roots

    def file(self):
        s = self.session
        return {
            "schema": "cad-workbench/1",
            "job": deepcopy(s.job),
            "trace": s.trace(),
            "revision": s.revision,
            "roots": list(self.roots),
            "rounds": deepcopy(self.log),
            "pending": deepcopy(s._queue),
        }

    def _save(self):
        atomic_json(self.storage / "project.json", self.file())

    def configure(self, values):
        with self.lock:
            public = {
                k: values[k]
                for k in ("mode", "base_url", "model", "thinking_control")
                if k in values
            }
            secret = values.get("api_key") or (
                self.secret if public == self.config else None
            )
            model = self.provider_factory(public, secret)
            bound_solver = (
                SolverRegistry() if isinstance(model, ArchivedModel) else self.solver
            )
            self.session.bind_model(
                model,
                bound_solver,
                probe=not isinstance(model, ArchivedModel),
                profile_changed=public != self.config,
                model_id=public.get("model"),
            )
            if self.round:
                self.round.cancel()
            self.round, self.next_card = None, None
            self.config, self.secret = public, secret
            atomic_json(self.storage / "model.json", public)
            self._save()
            return self.state()

    def generate(self, revision, project):
        with self.lock:
            self._current(revision, project)
            if self.session.finished:
                raise Rejection("PROJECT_COMPLETE")
            if self.round and self.round.busy:
                return self.state()
            if self.config.get("mode") == "replay" and self.round:
                return self.state()
            prior = self.round.feedback() if self.round else None
            if self.round:
                self.round.cancel()
            r = AlternativeRound(
                self.session, (revision, self.session.program.copy()), DIRECTIONS, prior
            )
            self.round, self.next_card = r, None
            model = self.session.model

            def finish():
                r.run(model)
                with self.lock:
                    if self.round is r:
                        self.log.append(r.archive())
                        self._save()

            threading.Thread(target=finish, name="cad-options", daemon=True).start()
            return self.state()

    def _current(self, revision, project):
        if project != self.project_id or revision != self.session.revision:
            raise Rejection("STALE", "工程版本已改变，请刷新。")

    def _presentation(self, row):
        card = {k: v for k, v in row.items() if k != "preview"}
        key = card["key"]
        card["direction"] = DIRECTIONS.get(key, ("后续预测",))[0]
        step = card.get("step")
        if step:
            p = self.session.job.get("presentation", {})
            labels = p.get("labels", {})
            args = step.get("args", [])
            ref = (
                args[-1].removeprefix("@") if args and isinstance(args[-1], str) else ""
            )
            op = step.get("op", "finish")
            card["title"] = (
                "提交完工检查"
                if op == "finish"
                else (OPS.get(op, op) + " · " + labels.get(ref, step.get("id", op)))
            )
            if op in ("cut", "fuse", "common") and ref in p.get("features", {}):
                card["title"] = p["features"][ref]
            card["description"] = p.get("descriptions", {}).get(ref, "")
        if "preview" in row:
            card.update({k: v for k, v in row["preview"].items() if k != "mesh"})
            card["has_mesh"] = row["preview"]["mesh"] is not None
        return card

    def state(self):
        with self.lock:
            s = self.session
            p = s.job.get("presentation", {})
            cards = (
                self.round.cards()
                if self.round
                else ([self.next_card] if self.next_card else [])
            )
            labels = p.get("labels", {})
            roots = [{"id": i, "name": labels.get(i, i)} for i in self.roots]
            tools = [
                {"id": i, "name": labels.get(i, i)}
                for i in p.get("construction", [])
                if i in s.program.bodies and i not in self.roots
            ]
            return {
                "id": self.project_id,
                "revision": s.revision,
                "name": s.job.get("project") or "未命名工程",
                "collection": p.get("project", "本地工程"),
                "code": p.get("code", "CAD"),
                "stage": p.get("stage", "建模"),
                "geometry": s.capabilities()["geometry"],
                "solver": self.solver.describe(),
                "mode": self.config.get("mode", "replay"),
                "model": self.config.get("model", ""),
                "roots": roots,
                "tools": tools,
                "history": s.history,
                "bindings": s.job["bindings"],
                "annotations": p.get("annotations", []),
                "round": self.round.id
                if self.round
                else (self.next_card or {}).get("ticket"),
                "busy": bool(self.round and self.round.busy),
                "cards": [self._presentation(c) for c in cards],
                "completed": bool(s.finished),
                "choices": [
                    json.loads(m["content"]).get("direction")
                    for m in s.messages
                    if m["role"] == "user"
                    and json.loads(m["content"]).get("event") == "designer_choice"
                ],
                "config": self.config,
                "restore_notice": self.restore_notice,
                "interface_error": deepcopy(s.interface_error),
            }

    def mesh(self, revision, project, kind, key, round_id=""):
        with self.lock:
            self._current(revision, project)
            if kind == "part":
                if key not in self.session.program.bodies:
                    raise Rejection("UNKNOWN_BODY")
                if key not in self.scene_cache:
                    prog = self.session.program
                    self.scene_cache[key] = self.session.geometry.mesh(
                        prog.commands, prog.bodies[key]
                    )
                return self.scene_cache[key]
            if self.round and self.round.id == round_id:
                row = next((r for r in self.round.cards() if r["key"] == key), {})
            elif (
                self.next_card
                and self.next_card["ticket"] == round_id
                and key == "continue"
            ):
                row = self.next_card
            else:
                raise Rejection("STALE")
            if row.get("status") != "ready":
                raise Rejection("OPTION_NOT_AVAILABLE")
            return row["preview"]["mesh"]

    def accept(self, revision, project, round_id, key):
        with self.lock:
            self._current(revision, project)
            if self.round and self.round.id == round_id:
                result = self.round.confirm(key)
            elif (
                self.next_card
                and key == "continue"
                and self.next_card["ticket"] == round_id
            ):
                result = self.session.accept(round_id)
            else:
                raise Rejection("STALE")
            self.round, self.next_card = None, None
            if result["status"] == "accepted":
                step = self.session.history[-1]
                if step["op"] not in ("derive", "solve"):
                    used = {
                        a[1:]
                        for a in step["args"]
                        if isinstance(a, str) and a.startswith("@")
                    }
                    self.roots = [k for k in self.roots if k not in used] + [step["id"]]
            if self.session.finished:
                self.roots = [v[1:] for v in self.session.finished["parts"].values()]
            self._save()
            if result["status"] == "rejected":
                raise Rejection(result["code"], result["detail"])
            self._continuation()
            return self.state()

    def _continuation(self):
        offer = self.session.continuation()
        if offer["status"] == "proposed":
            try:
                preview = first_preview(
                    self.session,
                    (self.session.revision, self.session.program.copy()),
                    offer["next"],
                )
                self.next_card = {
                    "key": "continue",
                    "ticket": offer["ticket"],
                    "status": "ready",
                    "step": offer["next"],
                    "preview": preview,
                }
            except Rejection as e:
                self.session._reject(e, offer["next"])
                self._save()

    def edit(self, instruction, bindings, revision, project):
        with self.lock:
            self._current(revision, project)
            result = self.session.edit(
                instruction, bindings=bindings, expected_revision=revision
            )
            if self.round:
                self.round.cancel()
            self.round, self.next_card = None, None
            self.scene_cache = {}
            self._save()
            if result["status"] == "rejected":
                raise Rejection(result["code"], result["detail"])
            return self.state()

    def export_step(self, selected, revision, project):
        with self.lock, TemporaryDirectory() as tmp:
            from io import BytesIO

            prog = self.session.program
            self._current(revision, project)
            self.session.require_current_interfaces()
            allowed = set(self.roots) | set(
                self.session.job.get("presentation", {}).get("construction", [])
            )
            if not selected or set(selected) - allowed:
                raise Rejection("NO_VISIBLE_BODY")
            pairs = [
                (prog.bodies[k], Path(tmp) / (name(k) + ".step"))
                for k in dict.fromkeys(selected)
            ]
            self.session.geometry.inspect(prog.commands, exports=pairs)
            if len(pairs) == 1:
                return pairs[0][1].name, pairs[0][1].read_bytes()
            output = BytesIO()
            with ZipFile(output, "w", ZIP_DEFLATED) as z:
                for _, p in pairs:
                    z.write(p, p.name)
            return "assembly-step.zip", output.getvalue()

    def close(self):
        with self.lock:
            if self.round:
                self.round.cancel()
            self.round = None
            self._save()
            self.session.close()
