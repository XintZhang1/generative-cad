from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from deepseek_api import FAMILY, MODEL
from history import DesignError
from naval_completion import (
    COMPLETION_BUDGET,
    decision,
    original_reply,
    prompt_for,
    semantic_operation,
    visible_prefix,
)
from naval_program import _RecordedDeepSeek
from test_naval_project import RectangularHull


ARCHIVE = Path(__file__).resolve().parent / "examples/kcs_shoulder_run"


class KcsCompletionTests(unittest.TestCase):
    def setUp(self):
        self.program = json.loads((ARCHIVE / "program.json").read_bytes())
        self.inputs = json.loads((ARCHIVE / "local_input.json").read_bytes())

    def test_offline_reply_rejects_any_extra_message_even_when_rehashed(self):
        def transport(method, endpoint, **kwargs):
            if endpoint == "/models":
                return {"data": [{"id": MODEL, "name": FAMILY}]}
            return {
                "id": "test",
                "model": MODEL,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"stage_end":true}'},
                    }
                ],
            }

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            payload = {"active_stage": "DETAIL"}
            provider = _RecordedDeepSeek(
                completion_budget=COMPLETION_BUDGET, transport=transport
            )
            expected = original_reply(folder, provider, payload)
            self.assertEqual(original_reply(folder, None, payload), expected)
            request = json.loads((folder / "request.json").read_bytes())
            request.update(thinking={"type": "enabled"}, reasoning_effort="low")
            raw = json.dumps(request).encode()
            (folder / "request.json").write_bytes(raw)
            receipt = json.loads((folder / "receipt.json").read_bytes())
            receipt["request_sha256"] = sha256(raw).hexdigest()
            (folder / "receipt.json").write_text(json.dumps(receipt), encoding="utf8")
            self.assertEqual(original_reply(folder, None, payload), expected)
            request["messages"].append(
                {"role": "user", "content": "The held-out answer is ..."}
            )
            raw = json.dumps(request).encode()
            (folder / "request.json").write_bytes(raw)
            receipt = json.loads((folder / "receipt.json").read_bytes())
            receipt["request_sha256"] = sha256(raw).hexdigest()
            (folder / "receipt.json").write_text(json.dumps(receipt), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "differs from this prefix request"):
                original_reply(folder, None, payload)

    def test_unseen_suffix_and_unused_relations_cannot_change_the_model_payload(self):
        def request(program):
            prefix = visible_prefix(program, "PRODUCTION", 1)
            return prompt_for(
                prefix,
                self.inputs,
                {
                    "native_pieces_by_kind": {"frame": 6},
                    "completed_drawing_requirements": ["catalogue spool for ballast"],
                },
                [{"closed": True, "actual_section_edges": 4}],
            )

        original = request(self.program)
        changed = deepcopy(self.program)
        changed["stages"][2]["ops"][1:] = [{"op": "unseen", "id": "secret_suffix"}]
        changed["stages"][3]["ops"] = []
        changed["relations"] = {
            "answer_only": ["sum", "water_od", "diametral_clearance"]
        }
        self.assertEqual(request(changed), original)
        self.assertEqual(original["executed_prefix"]["relations"], {})
        self.assertNotIn("prod_spool_service_water", json.dumps(original))
        self.assertEqual(
            set(original["allowed_operations"]), {"SPOOL", "ROUTE_PIPE", "PASSAGE"}
        )

    def test_typed_operation_with_wrong_stage_is_rejected(self):
        prefix = visible_prefix(self.program, "DETAIL", 3)
        op = {
            "id": "another_station",
            "op": "INTERSECT_STATION",
            "args": {"shell": "@hull", "x": "$station_delta"},
        }
        with self.assertRaisesRegex(DesignError, "outside the active DETAIL"):
            decision(prefix, {"relations": {}, "operation": op}, self.inputs, None, {})

    def test_future_relation_cannot_ride_on_an_unrelated_step(self):
        prefix = visible_prefix(self.program, "DETAIL", 3)
        op = self.program["stages"][1]["ops"][3]
        reply = {
            "relations": {"later_bore": ["sum", "water_od", "diametral_clearance"]},
            "operation": op,
        }
        with self.assertRaisesRegex(
            DesignError, "contribute to the selected operation"
        ):
            decision(prefix, reply, self.inputs, None, {})

    def test_end_requires_stage_release_and_never_appends_the_following_stage(self):
        prefix = visible_prefix(self.program, "PRODUCTION", 1)
        hull, cache = RectangularHull(), {}
        with self.assertRaisesRegex(ValueError, "drawing release requires"):
            decision(prefix, {"stage_end": True}, self.inputs, hull, cache)
        released = {**self.program, "stages": self.program["stages"][:3]}
        state, result = decision(
            released, {"stage_end": True}, self.inputs, hull, cache
        )
        self.assertEqual(state, "awaiting_user_confirmation")
        self.assertIs(result, released)
        state, _ = decision(self.program, {"stage_end": True}, self.inputs, hull, cache)
        self.assertEqual(state, "program_complete")

    def test_semantics_ignore_feature_and_relation_aliases_but_preserve_station_intent(
        self,
    ):
        prefix = visible_prefix(self.program, "PRODUCTION", 3)
        reference = self.program["stages"][2]["ops"][3]
        proposal = deepcopy(reference)
        proposal["id"] = "another_feature_name"
        proposal["args"]["diameter"] = "$own_bore"
        relations = {
            **prefix["relations"],
            "own_bore": ["sum", "diametral_clearance", "water_od"],
        }
        self.assertEqual(
            semantic_operation(prefix, relations, proposal),
            semantic_operation(prefix, self.program["relations"], reference),
        )
        proposal["args"]["host"] = "@det_bulkhead_divider_station"
        self.assertNotEqual(
            semantic_operation(prefix, relations, proposal),
            semantic_operation(prefix, self.program["relations"], reference),
        )


if __name__ == "__main__":
    unittest.main()
