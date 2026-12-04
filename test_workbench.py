import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from environment_codec import digest
from intranet.alternatives import AlternativeRound, DIRECTIONS
from intranet.providers import ChatCompletions
from intranet.replay import audit
from intranet.session import EngineeringSession
from workbench.desktop_state import Workbench, HERE

JOB = {
    "project": "local",
    "units": "m",
    "outputs": ["part"],
    "bindings": {"zero": 0, "a": 0.01, "b": 0.02, "c": 0.03},
}
KEYS = list(DIRECTIONS)


class TestKernel:
    def describe(self):
        return {"id": "test", "version": "1"}

    def inspect(self, commands, *, probes=(), exports=()):
        return [{"area_m2": 0.001, "volume_m3": c[-1] ** 3} for c in commands], []

    def mesh(self, commands, index):
        size = commands[index][-1]
        return {"p": [0, 0, 0, size, 0, 0, 0, size, 0], "i": [0, 1, 2], "edges": []}

    def close(self):
        pass


class Endpoint:
    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(3)
        self.reasoning = False
        shared = self

        class Route(BaseHTTPRequestHandler):
            def do_POST(self):
                packet = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                with shared.lock:
                    shared.requests.append(packet)
                control = json.loads(packet["messages"][-1]["content"])
                if control["event"] == "encode_request":
                    content = "OBS/" + digest(packet["messages"])[:14]
                else:
                    key = control["design_direction"]["id"]
                    shared.barrier.wait(timeout=5)
                    dim = ["$a", "$b", "$c"][KEYS.index(key)]
                    step = {
                        "id": "part_" + key,
                        "op": "box",
                        "args": ["$zero"] * 3 + [dim] * 3,
                    }
                    content = json.dumps(
                        {"actions": [step], "finish": {"part": "@" + step["id"]}}
                    )
                message = {"content": content}
                if shared.reasoning:
                    message["reasoning_content"] = "discard this diagnostic sentinel"
                data = json.dumps(
                    {
                        "model": "local-test",
                        "choices": [{"message": message, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 80,
                            "prompt_tokens_details": {"cached_tokens": 64},
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Route)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.model = ChatCompletions(
            f"http://127.0.0.1:{self.server.server_port}/v1",
            "local-test",
            thinking_control="vllm",
        )

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class WorkbenchTests(unittest.TestCase):
    def test_local_provider_shares_one_authored_code_and_only_adopts_selected_first_step(
        self,
    ):
        endpoint = Endpoint()
        self.addCleanup(endpoint.close)
        s = EngineeringSession(endpoint.model, TestKernel(), JOB)
        self.addCleanup(s.close)
        r = AlternativeRound(s, (s.revision, s.program.copy()), KEYS)
        r.run(endpoint.model)
        self.assertEqual([c["status"] for c in r.cards()], ["ready"] * 3)
        self.assertEqual(len(endpoint.requests), 4)
        self.assertEqual(s.history, [])
        self.assertEqual(s.revision, 0)
        self.assertTrue(
            all(
                q["chat_template_kwargs"] == {"enable_thinking": False}
                for q in endpoint.requests
            )
        )
        branches = endpoint.requests[1:]
        self.assertTrue(
            all(q["messages"][:-1] == branches[0]["messages"][:-1] for q in branches)
        )
        self.assertTrue(
            all(q["messages"][-2]["content"] == r.encoding.content for q in branches)
        )
        self.assertEqual(len({digest(c["preview"]["mesh"]) for c in r.cards()}), 3)
        self.assertEqual(r.confirm("process")["status"], "accepted")
        self.assertEqual([x["id"] for x in s.history], ["part_process"])
        self.assertEqual(
            s.continuation()["next"], {"finish": {"part": "@part_process"}}
        )
        audit(s.trace())

    def test_edit_invalidates_an_inflight_round_and_enters_the_next_encoding(self):
        endpoint = Endpoint()
        self.addCleanup(endpoint.close)
        s = EngineeringSession(endpoint.model, TestKernel(), JOB)
        self.addCleanup(s.close)
        r = AlternativeRound(s, (s.revision, s.program.copy()), KEYS)
        # The round has captured the old revision, even if its completions arrive after this edit.
        s.edit("double stock size", bindings={"a": 0.02}, expected_revision=0)
        r.run(endpoint.model)
        self.assertEqual(s.history, [])
        self.assertTrue(all(c["status"] == "failed" for c in r.cards()))
        new = AlternativeRound(s, (s.revision, s.program.copy()), KEYS, r.feedback())
        new.run(endpoint.model)
        self.assertEqual(
            [c["status"] for c in new.cards()], ["ready", "duplicate", "ready"]
        )
        frames = [
            json.loads(m["content"]) for m in new.plan.request if m["role"] == "user"
        ]
        self.assertIn("double stock size", [r.get("instruction") for r in frames])
        self.assertIn("candidate_feedback", [r["event"] for r in frames])

    def test_response_with_reasoning_never_enters_the_context(self):
        endpoint = Endpoint()
        self.addCleanup(endpoint.close)
        endpoint.reasoning = True
        s = EngineeringSession(endpoint.model, TestKernel(), JOB)
        self.addCleanup(s.close)
        r = AlternativeRound(s, (s.revision, s.program.copy()), KEYS)
        r.run(endpoint.model)
        self.assertIsNone(r.encoding)
        self.assertEqual(len(endpoint.requests), 1)
        self.assertTrue(all(c["status"] == "failed" for c in r.cards()))
        self.assertNotIn(
            "diagnostic sentinel", json.dumps(s.trace()) + json.dumps(r.archive())
        )

    def test_restore_preserves_pending_ticket_semantics_without_a_model_call(self):
        endpoint = Endpoint()
        self.addCleanup(endpoint.close)
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder)
            (store / "project.json").write_text(json.dumps(JOB))
            make = lambda: Workbench(
                TestKernel, store, provider_factory=lambda *_: endpoint.model
            )
            w = make()
            st = w.state()
            w.generate(st["revision"], st["id"])
            end = time.monotonic() + 8
            while w.round.busy and time.monotonic() < end:
                time.sleep(0.02)
            a = w.accept(st["revision"], st["id"], w.round.id, "weight")
            self.assertEqual(a["cards"][0]["key"], "continue")
            old_ticket = a["round"]
            w.close()
            again = make()
            try:
                st = again.state()
                self.assertNotEqual(st["round"], old_ticket)
                self.assertEqual(
                    again.accept(st["revision"], st["id"], st["round"], "continue")[
                        "completed"
                    ],
                    True,
                )
                self.assertEqual(len(endpoint.requests), 4)
            finally:
                again.close()

    def test_genuine_sample_has_three_different_provider_decisions_and_local_assets(
        self,
    ):
        archive = json.loads((HERE / "example-directions.json").read_bytes())
        self.assertEqual(set(archive["decisions"]), set(KEYS))
        self.assertEqual(
            len({v["receipt"]["wire_sha256"] for v in archive["decisions"].values()}), 3
        )
        self.assertTrue(
            all(
                v["receipt"]["thinking"] == "disabled"
                for v in archive["decisions"].values()
            )
        )
        self.assertTrue(
            (HERE / "assets/vendor/NotoSansSC.woff2").stat().st_size > 100000
        )
        self.assertNotIn(
            'src="https://', (HERE / "assets/index.html").read_text(encoding="utf8")
        )
