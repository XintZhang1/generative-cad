from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from cad_loop_learning import BranchAdapter, FORMAT, features, load_adapter
from cad_loop_learning_study import result_return
from workflow_decoder import WorkflowDecoder
from workflow_runtime import WorkflowPredictor, vocabulary


class BranchLearningTests(unittest.TestCase):
    def test_policy_starts_from_base_scores_and_leaves_decoder_frozen(self):
        a = ["OP.locate_crossing", "S0", "S2"]
        b = ["OP.locate_crossing", "S1", "S2"]
        context = [
            "TASK",
            "passage",
            "ROUTE.ballast",
            "KERNEL",
            "ROUTE",
            "ROLE.ballast",
            "S0",
            "ROUTE",
            "ROLE.service_water",
            "S1",
            "HISTORY",
        ]
        words = vocabulary(
            [{"context": context, "target": a}, {"context": context, "target": b}]
        )
        model = WorkflowDecoder(len(words), 16, 1, 2, 64)
        engine = WorkflowPredictor(model, words, 64, "cpu", 8)
        arm = BranchAdapter(16)
        x, base = features(engine, context, [a, b])
        candidates = [a, [], ["not-a-symbol"], b]
        scores, states = engine.score_actions_with_states(context, candidates)
        self.assertEqual(scores, engine.score_actions(context, candidates))
        self.assertEqual(states[1:3], [None, None])
        self.assertEqual(engine.score_actions_with_states(context, []), ([], []))
        with torch.no_grad():
            ids = engine.prompt(context) + [engine.lookup[t] for t in b]
            reference, _ = model._hidden(torch.tensor([ids]))
            torch.testing.assert_close(states[-1], reference[0, -1])
        torch.testing.assert_close(
            torch.tensor(arm.scores(engine, context, [a, b])), base
        )
        loss = -arm(x, base)[0].log_softmax(0)[0]
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertGreater(arm.preference.weight.grad.abs().sum().item(), 0)
        interaction_arm = BranchAdapter(16, interactions=True)
        torch.testing.assert_close(interaction_arm(x, base)[0], base)
        with self.assertRaisesRegex(ValueError, "first branch"):
            features(engine, context + ["EVENT", *a], [b])
        with TemporaryDirectory() as d:
            checkpoint = Path(d) / "adapter.pt"
            torch.save(
                dict(
                    format=FORMAT,
                    width=16,
                    decoder_sha256="test",
                    weights=arm.state_dict(),
                ),
                checkpoint,
            )
            with self.assertRaisesRegex(ValueError, "identity"):
                load_adapter(checkpoint, "different")
            self.assertEqual(
                load_adapter(checkpoint, "test").scores(engine, context, [a, b]),
                arm.scores(engine, context, [a, b]),
            )
            torch.save(
                dict(
                    format=FORMAT,
                    width=16,
                    decoder_sha256="test",
                    interactions=True,
                    weights=interaction_arm.state_dict(),
                ),
                checkpoint,
            )
            self.assertEqual(
                load_adapter(checkpoint, "test").scores(engine, context, [a, b]),
                interaction_arm.scores(engine, context, [a, b]),
            )

    def test_terminal_reward_requires_geometry_and_task(self):
        outcome = {"actual_service": "ballast", "stages": [True, True, True, True]}
        self.assertEqual(result_return(outcome, "PRIORITY.trim_transfer"), (1, 1.0))
        self.assertEqual(result_return(outcome, "PRIORITY.wash_release"), (0, -0.25))
        outcome["stages"][0] = False
        self.assertEqual(result_return(outcome, "ROUTE.ballast"), (0, -1.0))
        outcome["stages"][0] = True
        outcome["stages"][-1] = False
        self.assertEqual(result_return(outcome, "PRIORITY.trim_transfer"), (0, -1.0))
