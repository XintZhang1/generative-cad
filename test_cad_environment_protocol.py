from argparse import Namespace
import json
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import unittest

from cad_decision_loop import DecisionLoop
from cad_environment import CadEnvironment
from cad_mcp import connect
from deepseek_api import DeepSeek, FAMILY, MODEL, ProviderError
from environment_trace import checkpoint, initial
from environment_study import jobs, pinned_digests, recorded_request, score
from history import DesignError
from plate_import import import_plate
from test_deepseek_environment import Scripted, bore, sleeve


class Transport(DeepSeek):
    def __init__(self):
        super().__init__()
        self.requests = []
        self.return_reasoning = False

    def request(self, method, endpoint, **kwargs):
        if method == "GET":
            return {"data": [{"id": MODEL, "name": FAMILY}]}
        self.requests.append(kwargs["json"])
        msg = {"content": '{ "kind" : "finish" }'}
        if self.return_reasoning:
            msg["reasoning_content"] = "unexpected"
        return {
            "id": "receipt",
            "model": MODEL,
            "choices": [{"finish_reason": "stop", "message": msg}],
            "usage": {
                "prompt_cache_hit_tokens": 128,
                "prompt_cache_miss_tokens": 21,
                "prompt_tokens": 149,
            },
        }


class ProtocolTests(unittest.TestCase):
    def test_malformed_provider_response_preserves_cache_receipt_and_exact_retry_input(
        self,
    ):
        class RetryTransport(Transport):
            def request(self, method, endpoint, **kwargs):
                envelope = super().request(method, endpoint, **kwargs)
                if method == "POST":
                    envelope["choices"][0]["message"]["content"] = (
                        ["{", "[]", "null"][len(self.requests) - 1]
                        if len(self.requests) <= 3
                        else '{"kind":"ask","question":"Confirm?"}'
                    )
                return envelope

        api, rows = RetryTransport(), []
        loop = DecisionLoop(CadEnvironment(sleeve()), api, journal=rows.append)
        self.assertEqual(loop.suggest()["status"], "needs_designer")
        attempts = [r for r in rows if r["event"] in ("provider_error", "decision")]
        self.assertEqual(
            [r["event"] for r in attempts], ["provider_error"] * 3 + ["decision"]
        )
        self.assertEqual(sum(r["prompt_cache_hit_tokens"] for r in loop.usage), 512)
        previous = []
        for i, row in enumerate(attempts):
            previous = recorded_request(previous, row)
            self.assertEqual(previous, api.requests[i]["messages"])
            self.assertTrue(row["receipt"]["completion_requested"])
            self.assertTrue(row["receipt"]["provider_response_received"])
            self.assertGreater(row["receipt"]["elapsed_s"], 0)

    def test_local_error_timing_is_not_a_provider_receipt(self):
        rows = []
        loop = DecisionLoop(
            CadEnvironment(sleeve()),
            Scripted(ProviderError("offline")),
            journal=rows.append,
        )
        self.assertEqual(loop.suggest()["status"], "provider_error")
        for event in ("decision", "stale_response"):
            rows.append(
                {
                    "event": event,
                    "receipt": {
                        "id": None,
                        "model": FAMILY,
                        "thinking": "disabled",
                        "elapsed_s": 0.1,
                    },
                    "decision": {"kind": "ask", "question": "Confirm?"},
                    "request": [
                        {"role": "system", "content": "CAD"},
                        {"role": "user", "content": "snapshot"},
                    ],
                }
            )
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = "\n".join(json.dumps(row) for row in rows).encode()
            (folder / "sleeve.jsonl").write_bytes(raw)
            result = score(
                next(job for job in jobs() if job[0] == "sleeve"),
                folder,
                False,
                sha256(raw).hexdigest(),
            )
        self.assertEqual(result["attempts_without_receipts"], 1)
        self.assertEqual(result["unknown_call_count"], 1)
        self.assertEqual(result["calls"], 2)
        self.assertGreater(loop.usage[0]["elapsed_s"], 0)

    def test_study_replay_requires_pinned_receipts_and_a_reconstructible_request(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = []
            for name, *_ in jobs():
                path = folder / (name + ".jsonl")
                path.write_bytes(json.dumps({"receipt": {"id": name}}).encode())
                rows.append(
                    {
                        "case": name,
                        "journal_sha256": sha256(path.read_bytes()).hexdigest(),
                    }
                )
            manifest = folder / "trusted.json"
            manifest.write_text(json.dumps({"cases": rows}), encoding="utf8")
            self.assertEqual(len(pinned_digests(folder, manifest)), len(rows))
            path.write_bytes(b'{"receipt":{"id":"changed"}}')
            with self.assertRaisesRegex(ValueError, "trusted manifest"):
                pinned_digests(folder, manifest)
        request = [
            {"role": "system", "content": "CAD"},
            {"role": "user", "content": "snapshot"},
        ]
        self.assertEqual(recorded_request([], {"request": request}), request)
        pair = [
            {"role": "assistant", "content": "inspect"},
            {"role": "user", "content": "result"},
        ]
        self.assertEqual(
            recorded_request(request, {"request_delta": {"keep": 2, "append": pair}}),
            request + pair,
        )
        with self.assertRaisesRegex(ValueError, "prefix"):
            recorded_request(request, {"request_delta": {"keep": 4, "append": pair}})

    def test_no_thinking_on_all_online_roles_and_measured_cache_receipt(self):
        api = Transport()
        for mode in ("assist", "teacher", "maintenance"):
            turn = api.generate_turn(mode, [{"role": "user", "content": "CAD"}])
            self.assertEqual(api.requests[-1]["thinking"], {"type": "disabled"})
            self.assertNotIn("reasoning_effort", api.requests[-1])
            self.assertEqual(turn.content, '{ "kind" : "finish" }')
            self.assertEqual(turn.receipt["prompt_cache_hit_tokens"], 128)
        api.return_reasoning = True
        with self.assertRaises(ProviderError):
            api.generate("assist", "CAD", {})

    def test_bore_diameter_and_connected_wall_are_independently_checked(self):
        doc = sleeve()
        doc["through_bore"] = {
            "diameter": "$bore",
            "entry_face": ">Z",
            "center_on_z_axis": True,
        }
        env = CadEnvironment(doc)
        sketch = env.apply(
            env.initial, {"kind": "cad", "step": ["ring", "plane", "circle", ["$bore"]]}
        )
        wrong = env.apply(
            sketch, {"kind": "cad", "step": ["cut", "ring", "cutThruAll", []]}
        )
        self.assertEqual(
            wrong.bore["openings"],
            [{"diameter_vs_symbol": "larger", "connected_through": True}],
        )
        with self.assertRaisesRegex(DesignError, "through-bore"):
            env.finish(wrong)
        right = env.apply(
            wrong,
            {
                "kind": "revise",
                "feature": "ring",
                "args": ["$cut_radius"],
                "relations": {"cut_radius": ["half", "bore"]},
            },
        )
        self.assertEqual(env.finish(right)["through_bore"]["status"], "verified")
        with self.assertRaisesRegex(DesignError, "designer"):
            env.apply(right, {"kind": "revise", "feature": "blank", "args": []})

    def test_legacy_plate_promotion_retains_native_material_and_binding_identity(self):
        source = json.loads(Path("examples/mounting_plate.json").read_bytes())
        general = import_plate(source)
        self.assertEqual(general["bindings"]["Xfix"], source["bindings"]["Xfix"])
        self.assertIn("left_front", general["plate_import"]["identity"])
        self.assertGreater(CadEnvironment(general).initial.execution.volume, 0)

    def test_checkpoint_keeps_current_state_and_last_diagnostic(self):
        env = CadEnvironment(sleeve())
        loop = DecisionLoop(env, Scripted(bore("missing")), repair_rounds=1)
        loop.suggest()
        obs = loop.observe()
        short = checkpoint(loop.messages, "CAD", obs, budget=1)
        self.assertEqual(short[:2], initial("CAD", obs))
        self.assertEqual(
            json.loads(short[-1]["content"])["prior"]["event"], "check_failed"
        )

    def test_real_stdio_trial_edit_and_stale_handle(self):
        args = Namespace(
            document=Path("examples/bicycle_pivot_sleeve.json"),
            mode="local",
            fixture=None,
            work_order="window-1",
            context=None,
        )
        with connect(args) as env:
            self.assertEqual(
                env.inspect(env.initial, {"target": "bore"})["equation"]["kind"], "half"
            )
            with self.assertRaises(DesignError):
                env.apply(env.initial, bore("absent"))
            candidate = env.apply(env.initial, bore())
            self.assertEqual(
                env.finish(candidate)["through_bore"]["status"], "verified"
            )
            revised = env.edit(env.initial, {"bindings": {"outside": 0.018}})
            self.assertEqual(env.observe(revised)["through_bore"]["status"], "unmet")
            with self.assertRaises(DesignError):
                env.commit(candidate)
