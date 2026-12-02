import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from workflow_evaluate import measure_domain, prefix_id
from workflow_public_comparison import align_predictions


class DistinctCommands:
    def batch(self, contexts, *, omit):
        return [dict(tokens=["OP.cut" if "sketch" in ctx else "OP.FINISH"], ended=True) for ctx in contexts]


class PublicPrefixMatchingTests(unittest.TestCase):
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
            (folder / "report.json").write_text(json.dumps(dict(
                checkpoint_sha256="checkpoint", corpus_sha256="frozen", quantization="none",
                domains={"public": {"full": measured}}, public_operation_ranking={"top1": 2},
            )), encoding="utf8")
            def check(records):
                items = [{"domain": "public", "condition": "full", "corpus_sha256": "frozen", **r} for r in records]
                (folder / "predictions.jsonl").write_text("\n".join(map(json.dumps, items)) + "\n", encoding="utf8")
                return align_predictions(folder, rows, "frozen")[0]

            self.assertEqual(check([detail[1], detail[2], detail[0]]), {
                prefix_id(rows[0]): "OP.cut", prefix_id(rows[1]): "OP.FINISH", prefix_id(rows[2]): "OP.cut",
            })
            for records, error in (
                (detail[:-1], "Missing"),
                ([detail[0], detail[1], detail[1]], "Duplicate"),
                ([{**detail[0], "prefix_id": detail[1]["prefix_id"]}, *detail[1:]], "source position"),
                ([{**detail[0], "corpus_sha256": "other"}, *detail[1:]], "corpus identity"),
                ([{k: v for k, v in detail[0].items() if k != "prefix_id"}, *detail[1:]], "regenerate"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    check(records)


if __name__ == "__main__":
    unittest.main()
