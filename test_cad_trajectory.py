import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from cad_kernel_loop import NativePassage, PassageSession
from cad_loop_learning_study import CalibrationPlate
from cad_trajectory import SessionJournal
from workflow_design_fixture import DesignFixture
from workflow_native_eval import committed


class JournalTests(unittest.TestCase):
    def test_preference_is_explicit_and_kept_apart_from_native_return(self):
        scene = CalibrationPlate(164)
        session = PassageSession(NativePassage(DesignFixture("calibration", scene)))
        client = SimpleNamespace(session=session)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "session.jsonl"
            journal = SessionJournal(path, "test-checkpoint")
            try:
                journal.start(client)
                journal.record(
                    client,
                    {"op": "edit", "station_m": float("nan")},
                    {"status": "error"},
                )
                for action in committed(scene, "ballast", 3) + [["OP.FINISH"]]:
                    session.apply_user_action(action)
                    journal.record(
                        client,
                        {"op": "apply", "tokens": action},
                        {"status": "committed"},
                    )
                journal.record(
                    client,
                    {"op": "feedback", "rating": "reject"},
                    {
                        "status": "recorded",
                        "target": "committed",
                        "tokens": ["OP.FINISH"],
                    },
                )
            finally:
                journal.close()
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf8").splitlines()
            ]
            self.assertEqual(rows[0]["checkpoint_sha256"], "test-checkpoint")
            self.assertEqual(rows[1]["before"]["steps"], [])
            self.assertTrue(rows[1]["request"]["invalid_request"])
            self.assertEqual(len(rows[-2]["terminal_witness"]["checks"]), 4)
            self.assertNotIn("explicit_preference", rows[-2])
            self.assertEqual(rows[-1]["explicit_preference"]["rating"], "reject")
            self.assertNotIn("terminal_witness", rows[-1])
            with self.assertRaises(FileExistsError):
                SessionJournal(path, "another-test-checkpoint")
