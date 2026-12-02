import unittest

import torch

from cad_cpu_decode import decode, restricted_scores
from workflow_decoder import WorkflowDecoder
from workflow_runtime import END, PAD, START, UNKNOWN, WorkflowPredictor


class PrefixSupports:
    def __init__(self, *supports):
        self.supports = supports

    def allowed(self, prefix):
        return self.supports[len(prefix)]


class CpuDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        words = [
            PAD,
            UNKNOWN,
            START,
            END,
            "TASK",
            "KERNEL",
            "HISTORY",
            "OP.x",
            "S1",
            "S2",
            "S3",
            "EVENT",
        ]
        with torch.random.fork_rng():
            torch.manual_seed(173)
            cls.model = WorkflowDecoder(
                len(words),
                width=16,
                layers=1,
                heads=2,
                context=32,
                symbol_ids=[8, 9, 10],
            ).eval()
        cls.engine = WorkflowPredictor(cls.model, words, 32, "cpu", 5)
        cls.context = ["TASK", "KERNEL", "S1", "S2", "S1", "HISTORY"]

    @torch.inference_mode()
    def test_compact_scores_are_dense_pointer_scores_on_every_allowed_id(self):
        for prompt in ([4, 5, 8, 9, 8, 6, 2], [4, 5, 6, 2]):
            _, cache = self.model.prefill(torch.tensor([prompt]))
            token = torch.tensor([[7]])
            dense, _ = self.model.decode_step(token, cache)
            hidden, bank, _ = self.model.advance(token, cache)
            for support in ((8, 10), (7, 9, 3), (5, 2)):
                ids = torch.tensor(support)
                actual = restricted_scores(self.model, hidden, bank, ids)
                torch.testing.assert_close(
                    actual, dense.index_select(1, ids), atol=1e-6, rtol=1e-5
                )

    def test_budget_exhaustion_and_unbound_slot_remain_unterminated(self):
        compiler = PrefixSupports({"OP.x"}, {"missing"})
        for sparse in (True, False):
            result = decode(self.engine, self.context, compiler, sparse=sparse)
            self.assertFalse(result["ended"])
            self.assertEqual(result["tokens"], ["OP.x"])
            self.assertEqual(result["stop_reason"], "no_valid_binding")
            result = decode(
                self.engine,
                self.context,
                PrefixSupports(*([{"S1"}] * 5)),
                sparse=sparse,
            )
            self.assertFalse(result["ended"])
            self.assertEqual(result["stop_reason"], "budget")

    def test_feedback_and_stochastic_choices_use_only_the_supported_tokens(self):
        compiler = PrefixSupports({"OP.x"}, {"S1", "S2"}, {END})
        before = list(self.context)
        for temperature in (0, 1.2):
            kw = dict(
                feedback=["EVENT", "OP.x", "S1", "DIAG.unknown"],
                temperature=temperature,
                seed=6,
            )
            dense = decode(self.engine, self.context, compiler, **kw)
            sparse = decode(self.engine, self.context, compiler, sparse=True, **kw)
            self.assertEqual(dense, sparse)
            self.assertEqual(before, self.context)
            self.assertTrue(dense["ended"])
            self.assertIn(dense["tokens"][1], {"S1", "S2"})
            self.assertEqual(dense["feedback_tokens_used"], ["EVENT", "OP.x", "S1"])
            self.assertEqual(dense["feedback_oov"], ["DIAG.unknown"])
        with self.assertRaises(ValueError):
            decode(self.engine, self.context, compiler, feedback=[START])

    def test_prompt_history_has_priority_over_feedback_and_no_compiler_matches_model(
        self,
    ):
        self.assertEqual(
            self.engine.predict(self.context)["tokens"],
            decode(self.engine, self.context)["tokens"],
        )
        tokens = self.context + ["S3"] * 50
        result = decode(self.engine, tokens, PrefixSupports({END}), feedback=["EVENT"])
        self.assertEqual(result["feedback_overflow"], ["EVENT"])
        self.assertEqual(result["feedback_tokens_used"], [])
