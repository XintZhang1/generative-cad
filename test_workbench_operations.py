import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from zipfile import ZipFile

from intranet.compiler import Rejection
from intranet.chat_types import IncompleteResponse
from intranet.decision_contract import response_format
from intranet.planning import decode_batch
from intranet.providers import ChatCompletions
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from intranet.alternatives import first_preview
from intranet.replay import audit
from test_workbench import Endpoint, JOB, TestKernel
from workbench import operations
from workbench.desktop_state import Workbench
from workbench.picking import inspect_pick


class WorkbenchOperationTests(unittest.TestCase):
    def bench(self, root):
        work = Workbench(TestKernel, root)
        self.addCleanup(work.close)
        return work

    def wait(self, work):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            s = work.state()
            if not s["busy"]:
                return s
            time.sleep(0.02)
        self.fail("automatic requests did not finish")

    def test_named_empty_projects_survive_switch_and_invalid_creation(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        w = self.bench(Path(folder.name))
        empty = w.create({"name": "Bearing seat", "brief": "Machine the seat"})
        self.assertEqual(
            (empty["history"], empty["roots"], empty["bindings"]), ([], [], {"zero": 0})
        )
        with self.assertRaises(Rejection):
            w.create(
                {"name": "Invalid", "brief": "Inspect", "bindings": {"bad key": 3}}
            )
        self.assertEqual(w.state()["id"], empty["id"])
        new = w.edit("Bearing diameter", {"bore": 0.018}, 0, empty["id"], define=True)
        self.assertEqual(new["revision"], 1)
        w.create({"name": "Other", "brief": "Other design"})
        saved = next(r for r in w.state()["recents"] if r["name"] == "Bearing seat")
        reopened = w.recent(saved["id"])
        self.assertEqual(reopened["bindings"]["bore"], 0.018)
        with self.assertRaisesRegex(Rejection, "STALE"):
            w.edit("obsolete", {"bore": 0}, 1, empty["id"])
        with self.assertRaisesRegex(Rejection, "UNKNOWN_PROJECT"):
            w.recent("../project")

    def test_save_calls_actual_chat_path_installs_repairs_and_reencodes_edit(self):
        endpoint = Endpoint()
        self.addCleanup(endpoint.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Path(tmp.name)
        w = self.bench(store)
        w.open(JOB)
        full = endpoint.model.url
        w.configure(
            {
                "mode": "local",
                "model": "local-test",
                "base_url": full,
                "thinking_control": "vllm",
            }
        )
        s = self.wait(w)
        self.assertEqual(
            (
                s["activity"]["sent"],
                s["activity"]["received"],
                s["activity"]["verified"],
            ),
            (4, 4, 3),
        )
        self.assertTrue(all("response_format" in p for p in endpoint.requests[1:]))
        self.assertTrue(
            all(
                q["messages"][:-1] == endpoint.requests[1]["messages"][:-1]
                for q in endpoint.requests[1:]
            )
        )
        self.assertEqual(
            endpoint.requests[1]["messages"][:-2], endpoint.requests[0]["messages"]
        )
        accepted = w.accept(s["revision"], s["id"], s["round"], "weight")
        audit(w.session.trace())
        w.edit("Increase c", {"c": 0.031}, accepted["revision"], s["id"])
        s = self.wait(w)
        self.assertTrue(
            any("Increase c" in m["content"] for m in endpoint.requests[4]["messages"])
        )
        skill = store / "skills" / operations.SKILL_NAME / "SKILL.md"
        skill.write_text("drift")
        w.repair()
        self.wait(w)
        self.assertEqual(
            skill.read_bytes(), (operations.SKILL / "SKILL.md").read_bytes()
        )
        self.assertEqual(
            json.loads((store / "operations.json").read_bytes())["stage"], "ready"
        )
        with self.assertRaisesRegex(Rejection, "UNKNOWN_BODY"):
            first_preview(
                w.session,
                (s["revision"], w.session.program.copy()),
                {"finish": {"part": "@absent"}},
            )

    def test_configuring_empty_project_probes_then_first_datum_starts_branches(self):
        api = Endpoint()
        self.addCleanup(api.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        w = self.bench(Path(tmp.name))
        s = w.create({"name": "New", "brief": "new part"})
        w.configure({"mode": "local", "model": "local-test", "base_url": api.model.url})
        self.assertEqual(self.wait(w)["activity"]["stage"], "connected")
        self.assertEqual(len(api.requests), 1)
        w.edit("Define a", {"a": 0.01}, s["revision"], s["id"], define=True)
        s = self.wait(w)
        self.assertEqual(len(api.requests), 5)
        self.assertEqual(s["activity"]["verified"], 1)

    def test_boolean_bore_pick_maps_diameter_to_upstream_design_dimension(self):
        symbols = {
            "z": 0,
            "height": 0.02,
            "outer": 0.03,
            "diameter": 0.02,
            "inner": 0.01,
        }
        job = {
            "bindings": {k: v for k, v in symbols.items() if k != "inner"},
            "relations": [
                {"id": "inner", "op": "derive", "args": ["half", "$diameter"]}
            ],
        }
        history = [
            {
                "id": "base",
                "op": "cylinder",
                "args": ["$z"] * 3 + ["$outer", "$height"],
            },
            {
                "id": "drill",
                "op": "cylinder",
                "args": ["$z"] * 3 + ["$inner", "$height"],
            },
            {"id": "ring", "op": "cut", "args": ["@base", "@drill"]},
        ]
        mesh = {
            "p": [0.01, 0, 0, 0, 0.01, 0, 0.01, 0, 0.02],
            "i": [0, 1, 2],
            "face_ends": [1],
        }
        hit = inspect_pick(job, history, symbols, mesh, "ring", 0)
        self.assertEqual(
            hit["dimensions"],
            [
                {
                    "feature": "drill",
                    "symbol": "inner",
                    "label": "直径",
                    "factor": 2,
                    "value_m": 0.01,
                    "bindings": ["diameter"],
                }
            ],
        )
        with self.assertRaisesRegex(Rejection, "INVALID_PICK"):
            inspect_pick(job, history, symbols, mesh, "ring", -1)

    def test_offline_wheel_repair_verifies_install_and_distribution(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wheels = root / "wheels"
            wheels.mkdir()
            wheel = wheels / "demo.whl"
            member = "demo/__init__.py"
            expected = b"value = 1"
            with ZipFile(wheel, "w") as z:
                z.writestr(member, expected)
            rel = "runtime/python/Lib/site-packages/" + member
            manifest = {
                rel: hashlib.sha256(expected).hexdigest(),
                "wheels/demo.whl": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            }
            (root / "manifest.sha256.json").write_text(json.dumps(manifest))
            self.assertEqual(operations.repair_runtime(root)["repaired"], 1)
            self.assertEqual(operations.repair_runtime(root)["repaired"], 0)
            (root / rel).write_bytes(b"damaged")
            with ZipFile(wheel, "a") as z:
                z.writestr("extra", b"unexpected")
            with self.assertRaisesRegex(ValueError, "wheel"):
                operations.repair_runtime(root)
            self.assertEqual((root / rel).read_bytes(), b"damaged")

    def test_available_refs_and_fresh_ids_only_apply_to_next_proposal(self):
        event = {
            "legal_operations": {"box": ["x"] * 6, "cut": ["@a", "@b"], "derive": []},
            "symbols_already_bound": ["r"],
            "existing_bodies": [],
            "fresh_id_prefix": "r3_",
            "required_outputs": ["part"],
        }
        shape = response_format([{"content": json.dumps(event)}])["json_schema"][
            "schema"
        ]["properties"]
        first = shape["actions"]["items"]["anyOf"][0]["properties"]
        for variant in shape["actions"]["items"]["anyOf"]:
            self.assertEqual(list(variant["properties"])[:2], ["id", "op"])
        self.assertNotIn("cut", first["op"]["enum"])
        self.assertEqual(["$r"], first["args"]["items"]["enum"])
        self.assertRegex("r3_stock", first["id"]["pattern"])
        self.assertNotRegex("stock", first["id"]["pattern"])
        self.assertTrue(
            any(
                "cut" in v["properties"]["op"].get("enum", [])
                for v in shape["ahead"]["items"]["anyOf"]
            )
        )
        head = {"op": "cylinder", "id": "r3_stock", "args": ["$r"] * 5}
        tail = {"op": "derive", "id": "r3_half", "args": ["half", "$r"]}
        self.assertEqual(
            decode_batch(
                {"actions": [head], "ahead": [tail], "finish": {"part": "@r3_stock"}}, 2
            ),
            [head, tail, {"finish": {"part": "@r3_stock"}}],
        )

    def test_site_fallback_and_transient_retry_are_bounded(self):
        formats = []
        control = {
            "legal_operations": {"derive": []},
            "symbols_already_bound": ["r"],
            "existing_bodies": [],
            "fresh_id_prefix": "r0_",
            "required_outputs": ["part"],
        }

        class Route(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                form = body.get("response_format", {}).get("type")
                formats.append(form)
                if len(formats) == 1:
                    code, text = 503, "temporary"
                elif form:
                    code, text = 400, "unsupported response_format"
                else:
                    code, text = (
                        200,
                        json.dumps(
                            {
                                "choices": [
                                    {
                                        "finish_reason": "stop",
                                        "message": {
                                            "content": '```json\n{"actions":[]}\n```'
                                        },
                                    }
                                ]
                            }
                        ),
                    )
                self.send_response(code)
                self.end_headers()
                self.wfile.write(text.encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Route)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = ChatCompletions(
                f"http://127.0.0.1:{server.server_port}/v1", "site", structured=True
            )
            turn = model.generate_turn(
                "assist", [{"role": "user", "content": json.dumps(control)}]
            )
            self.assertEqual(
                formats, ["json_schema", "json_schema", "json_object", None]
            )
            self.assertEqual(turn.action, {"actions": []})
            self.assertEqual(turn.receipt["http_attempts"], 4)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_encoding_length_retry_preserves_prefix_and_metering(self):
        requests = []
        finish_reasons = iter(("length", "stop", "length", "length"))

        class Route(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                reason = next(finish_reasons)
                count = body["max_tokens"] if reason == "length" else 5
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({
                    "choices": [{"finish_reason": reason, "message": {"content": "cad/e1"}}],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": count,
                              "prompt_tokens_details": {"cached_tokens": 1150}},
                }).encode())

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Route) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                model = ChatCompletions(f"http://127.0.0.1:{server.server_port}/v1", "site", max_tokens=1536)
                messages = [{"role": "user", "content": "encoded environment"}]
                reply = model.encode_feedback(messages)
                with self.assertRaises(IncompleteResponse) as error:
                    model.encode_feedback(messages)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual([r["max_tokens"] for r in requests], [384, 1536, 384, 1536])
        self.assertTrue(all(r["messages"] == messages for r in requests))
        self.assertEqual(reply.receipt["truncated_encoding"]["completion_tokens"], 384)
        self.assertEqual(reply.receipt["completion_tokens"], 5)
        self.assertEqual(error.exception.receipt["prompt_cache_hit_tokens"], 1150)
        self.assertEqual(error.exception.receipt["finish_reason"], "length")

    def test_dimension_labels_and_diameter_scaling_belong_to_the_project(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Workbench(TestKernel, Path(folder))
            try:
                self.assertEqual(work.state()["dimension_display"]["outer_r"], ["法兰外径", 2])
                bike = work.create({"name": "Bicycle", "brief": "Rear wheel",
                                    "bindings": {"outer_r": 0.343}})
                self.assertEqual(bike["dimension_display"], {})
                self.assertEqual(bike["bindings"]["outer_r"], 0.343)
            finally:
                work.close()

    @unittest.skipUnless(os.name == "nt", "Windows DPAPI")
    def test_protected_key_is_bound_to_site_and_can_be_forgotten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = {"mode": "local", "base_url": "http://one.example/v1", "model": "A"}
            key = "local-test-only-credential"
            operations.save_credential(root, cfg, key, True)
            vault = next((root / "credentials").iterdir())
            self.assertNotIn(key.encode(), vault.read_bytes())
            self.assertEqual(operations.read_credential(root, cfg), key)
            self.assertIsNone(operations.read_credential(root, dict(cfg, model="B")))
            operations.save_credential(root, cfg, key, False)
            self.assertFalse(vault.exists())
