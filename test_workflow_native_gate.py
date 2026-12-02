import unittest
from types import SimpleNamespace

import torch

from workflow_decoder import WorkflowDecoder
from workflow_native_eval import FINISH, ROOT, evaluate, inference_metadata, terminated_action
from workflow_runtime import WorkflowPredictor


class NativeGateTests(unittest.TestCase):
    def test_truncated_commands_and_finish(self):
        for tokens in (["OP.locate_crossing", "S1", "S3"], FINISH):
            with self.subTest(tokens=tokens):
                def batch(_):
                    return [dict(tokens=tokens, ended=False)]

                with self.assertRaisesRegex(ValueError, "without END"):
                    terminated_action(batch, [])
                self.assertEqual(terminated_action(lambda _: [dict(tokens=tokens, ended=True)], []), tokens)

    def test_packed_weights_are_counted_once(self):
        model = WorkflowDecoder(16, 8, 2, 2, 32, [4, 5]).eval()
        total = sum(p.numel() for p in model.parameters())
        integer = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        for decoder in (model, integer):
            engine = SimpleNamespace(model=decoder, context=32, device=torch.device("cpu"))
            meta = inference_metadata(engine, sampled=False, typed_beam=False)
            self.assertEqual(meta["parameters"], total)
            self.assertEqual(meta["architecture_parameters"], total)
            self.assertEqual(meta["retained_float_parameters"] + meta["packed_qint8_weight_parameters"], total)
            self.assertEqual(total, sum(meta[key] for key in (
                "registered_float_parameters", "packed_qint8_weight_parameters", "packed_float_bias_parameters"
            )))
            self.assertEqual(meta["packed_qint8_weight_parameters"] > 0, decoder is integer)
            self.assertEqual(meta["quantized_projections"] > 0, decoder is integer)

    @unittest.skipUnless(
        (ROOT / "data/ship-kcs/KCS_hull_SVA.igs").is_file()
        and (ROOT / "out/workflow-decoder/compact-cpu-int8.pt").is_file(),
        "requires the public KCS hull and the trained compact decoder",
    )
    def test_missing_end_after_valid_native_actions_fails_all_three_workflows(self):
        engine = WorkflowPredictor.load(ROOT / "out/workflow-decoder/compact-cpu-int8.pt")

        def withhold_finish_end(contexts):
            results = engine.batch(contexts)
            return [{**row, "ended": row["ended"] and row["tokens"] != FINISH} for row in results]

        torch.set_num_threads(2)
        result = evaluate(withhold_finish_end)
        for cases, expected in ((result["cases"], 6), (result["assembly"]["cases"], 2),
                                (result["cae_prep"]["cases"], 4)):
            self.assertEqual(len(cases), expected)
            for row in cases:
                self.assertFalse(row["passed"])
                self.assertIn("without END: ['OP.FINISH']", row["error"])
                self.assertNotIn(FINISH, row["generated"])


if __name__ == "__main__":
    unittest.main()
