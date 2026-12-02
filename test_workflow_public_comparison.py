import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import tracemalloc
import unittest

from workflow_evaluate import measure_domain, prefix_id
from workflow_public_comparison import align_predictions


class DistinctCommands:
    def batch(self, contexts, *, omit):
        return [dict(tokens=["OP.cut" if "sketch" in ctx else "OP.FINISH"], ended=True) for ctx in contexts]


class PublicPrefixMatchingTests(unittest.TestCase):
    def test_large_unscored_predictions_are_hashed_without_retaining_their_payload(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "predictions.jsonl"
            row = {"domain": "fusion", "condition": "full", "checkpoint_sha256": "checkpoint",
                   "detail": "x" * 8192}
            line = json.dumps(row).encode() + b"\r\n"
            checksum = sha256()
            with source.open("wb") as stream:
                for _ in range(2048):
                    stream.write(line)
                    checksum.update(line)
            (folder / "report.json").write_text(json.dumps({
                "corpus_sha256": "corpus", "quantization": "none", "checkpoint_sha256": "checkpoint",
                "predictions_sha256": checksum.hexdigest(), "domains": {"public": {"full": {"operation": {"correct": 0}}}},
                "public_operation_ranking": {"top1": 0},
            }), encoding="utf8")
            tracemalloc.start()
            try:
                self.assertEqual(align_predictions(folder, [], "corpus", "checkpoint"), ({}, checksum.hexdigest()))
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak, source.stat().st_size // 4)
            with source.open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "file digest"):
                align_predictions(folder, [], "corpus", "checkpoint")

    def test_reordered_predictions_with_repeated_targets_and_input_tokens(self):
        base = dict(split="test", domain="public", family="shared", source="archive", source_id="part-A",
                    prefix_length=1, target=["OP.cut"], context=["TASK", "KERNEL", "HISTORY", "sketch"])
        rows = [base, {**base, "prefix_length": 2, "context": [*base["context"][:3], "extrude"]},
                {**base, "source_id": "part-B"}]
        measured, detail = measure_domain(DistinctCommands(), rows, (), 5, 1024)
        self.assertEqual(len({p["prefix_id"] for p in detail}), 3)
        self.assertEqual(prefix_id({**base, "target": ["OP.FINISH"]}), prefix_id(base))
        self.assertNotEqual(prefix_id({**base, "context": ["changed"]}), prefix_id(base))
        with self.assertRaisesRegex(ValueError, "Duplicate evaluation prefix"):
            measure_domain(DistinctCommands(), [*rows, base], (), 5, 1024)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = dict(
                checkpoint_sha256="checkpoint", corpus_sha256="frozen", quantization="none",
                domains={"public": {"full": measured}}, public_operation_ranking={"top1": 2},
            )

            def check(records):
                items = [{"domain": "public", "condition": "full", "corpus_sha256": "frozen",
                          "checkpoint_sha256": "checkpoint", **r} for r in records]
                payload = ("\n".join(map(json.dumps, items)) + "\n").encode("utf8")
                (folder / "predictions.jsonl").write_bytes(payload)
                (folder / "report.json").write_text(json.dumps(
                    {**report, "predictions_sha256": sha256(payload).hexdigest()}
                ), encoding="utf8")
                return align_predictions(folder, rows, "frozen", "checkpoint")[0]

            self.assertEqual(check([detail[1], detail[2], detail[0]]), {
                prefix_id(rows[0]): "OP.cut", prefix_id(rows[1]): "OP.FINISH", prefix_id(rows[2]): "OP.cut",
            })
            for records, error in (
                (detail[:-1], "Missing"),
                ([detail[0], detail[1], detail[1]], "Duplicate"),
                ([{**detail[0], "prefix_id": detail[1]["prefix_id"]}, *detail[1:]], "source position"),
                ([{**detail[0], "corpus_sha256": "other"}, *detail[1:]], "corpus identity"),
                ([{**detail[0], "checkpoint_sha256": "other"}, *detail[1:]], "different checkpoint"),
                ([{k: v for k, v in detail[0].items() if k != "prefix_id"}, *detail[1:]], "regenerate"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    check(records)

            check(detail)
            source = folder / "predictions.jsonl"
            other_rows = [json.loads(line) for line in source.read_bytes().splitlines()]
            other_rows[0]["model"], other_rows[1]["model"] = other_rows[1]["model"], other_rows[0]["model"]
            self.assertEqual(sum(row["model"] == row["expected"] for row in other_rows), 2)
            source.write_bytes(("\n".join(map(json.dumps, other_rows)) + "\n").encode("utf8"))
            with self.assertRaisesRegex(ValueError, "file digest"):
                align_predictions(folder, rows, "frozen", "checkpoint")
            with self.assertRaisesRegex(ValueError, "report belongs to a different checkpoint"):
                align_predictions(folder, rows, "frozen", "foreign-checkpoint")


if __name__ == "__main__":
    unittest.main()
