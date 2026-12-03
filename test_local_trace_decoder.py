import unittest

from environment_trace import delta, frame, initial
from local_trace_decoder import materialize, state_from
from train_trace_preferences import examples


class LocalTraceTests(unittest.TestCase):
    def test_reconstructs_only_committed_changes_and_last_feedback(self):
        state = {
            "revision": 0,
            "history": [],
            "task": "First release utility water.",
            "symbols": {},
        }
        messages = initial("CAD", state)
        messages.append(
            frame(
                "check_failed",
                0,
                attempted={"tokens": ["wrong"]},
                check={"code": "REFERENCE_SYNTAX"},
            )
        )
        restored, feedback = state_from(messages)
        self.assertEqual(restored, state)
        self.assertEqual(feedback[0]["check"]["code"], "REFERENCE_SYNTAX")
        after = {
            **state,
            "revision": 1,
            "history": [["OP.locate_crossing", "S8", "S5"]],
        }
        messages.append(frame("accepted", 1, delta=delta(state, after)))
        self.assertEqual(state_from(messages), (after, []))

    def test_preferences_preserve_real_compiler_rejections_and_slot_spelling(self):
        rows = examples(4, 17, compiler_feedback=True)
        repairs = [r for r in rows if r["frame"] == "compiler_repair"]
        self.assertEqual(len(repairs), 12)
        self.assertTrue(
            all(
                r["check"]["status"] == "reject" and r["target"] != r["rejected"]
                for r in repairs
            )
        )
        bad = materialize(
            ["OP.cut_passage", "R0", "H"], {}, {"R0": "S24", "H": "S31"}, []
        )
        self.assertEqual(bad["tokens"], ["OP.cut_passage", "S24", "S31"])
