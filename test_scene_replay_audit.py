from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from design_context import model_context
from scene_brief import prepare_brief
from scene_generation import dump
from scene_replay_audit import compiler_provenance, request_comparison


class ReplayProvenanceTests(unittest.TestCase):
    def test_compare_recorded_versions_and_identify_missing_files(self):
        before, after = "a" * 64, "b" * 64
        current = {"compiler.py": after, "units.py": before}
        with TemporaryDirectory() as root:
            path = Path(root)
            for record in (None, {"model": "DeepSeek-V4.1-Flash"}):
                if record is not None:
                    dump(path / "result.json", record)
                result = compiler_provenance(path, current)
                self.assertEqual(result["original_status"], "unavailable")
                self.assertIsNone(result["original_source_sha256"])
                self.assertEqual(result["current_source_sha256"], current)
                self.assertFalse(result["complete"])
                self.assertEqual(
                    set(result["files"].values()), {"original_unavailable"}
                )
            digest = dict.fromkeys(current, before)
            dump(path / "result.json", {"source_sha256": digest})
            result = compiler_provenance(path, current)
            self.assertEqual(result["original_source_sha256"], digest)
            self.assertTrue(result["complete"])
            self.assertEqual(
                result["files"], {"compiler.py": "changed", "units.py": "unchanged"}
            )
            dump(
                path / "result.json",
                {"source_sha256": {"compiler.py": "bad", "old.py": before}},
            )
            result = compiler_provenance(path, current)
            self.assertFalse(result["complete"])
            self.assertEqual(
                result["files"],
                {
                    "compiler.py": "original_invalid",
                    "old.py": "current_unavailable",
                    "units.py": "original_unavailable",
                },
            )

    def test_preserve_request_task_and_compare_using_production_brief(self):
        brief = "底板长24 cm。"
        _, prepared = prepare_brief({"context": brief, "units": "m"})
        legacy = model_context(brief)
        self.assertNotEqual(prepared, legacy)
        with TemporaryDirectory() as root:
            path = Path(root) / "request.json"
            missing = request_comparison(path, prepared, legacy)
            self.assertEqual(missing["status"], "unavailable")
            self.assertIsNone(missing["recorded_task"])
            for text, state in (
                (prepared, "matches_prepared"),
                (legacy, "matches_legacy_only"),
                ("a different task", "mismatch"),
            ):
                dump(path, {"model": "DeepSeek-V4.1-Flash", "payload": {"task": text}})
                row = request_comparison(path, prepared, legacy)
                self.assertEqual(row["status"], state)
                self.assertEqual(row["prepared_task"], prepared)
                self.assertEqual(row["recorded_task"], text)
                self.assertEqual(
                    row["request_sha256"], sha256(path.read_bytes()).hexdigest()
                )


if __name__ == "__main__":
    unittest.main()
