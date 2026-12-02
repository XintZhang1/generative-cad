import math
import unittest
from types import SimpleNamespace

import torch

from cad_multistep_return import (
    Decision,
    Policy,
    action_key,
    collect,
    coverage,
    evaluate,
    trajectory,
)
from workflow_corpus import penetration_context


class TwoStepReturnTests(unittest.TestCase):
    def test_one_sampled_terminal_return_updates_both_decisions(self):
        first = Decision([["a"], ["b"]], torch.tensor([0.7, -0.1]), torch.eye(4)[:2])
        second = Decision([["c"], ["d"]], torch.tensor([-0.6, 0.4]), torch.eye(9)[:2])
        other_second = Decision(second.actions, second.base.flip(0), second.features)
        outcomes = [
            [dict(finished=j == 1, service="ballast") for j in range(2)]
            for i in range(2)
        ]
        project = SimpleNamespace(
            first=[first, first],
            second=[[second, other_second], [second, other_second]],
            outcomes=outcomes,
        )
        for two_steps in (False, True):
            policy = Policy()
            logp, reward, (i, j), recorded = trajectory(
                policy, project, 0, torch.Generator().manual_seed(7), two_steps, 0.2
            )
            self.assertIsNotNone(i)
            self.assertEqual(reward, 1.0 if j == 1 else -1.0)
            advantage = reward - 0.3
            (-advantage * logp).backward()
            expected_logp = math.log(recorded[0]) + (
                math.log(recorded[1]) if two_steps else 0
            )
            self.assertAlmostEqual(logp.item(), expected_logp, places=6)
            for slot, (state, draw, parameter) in enumerate(
                ((first, i, policy.route), (project.second[0][i], j, policy.bore))
            ):
                soft = state.base.softmax(0)
                prob = 0.8 * soft[draw] + 0.2 / len(soft)
                self.assertAlmostEqual(recorded[slot], float(prob), places=7)
                if slot == 1 and not two_steps:
                    self.assertIsNone(parameter.grad)
                    continue
                gradient = (
                    -advantage
                    * 0.8
                    * soft[draw]
                    / prob
                    * (state.features[draw] - soft @ state.features)
                )
                torch.testing.assert_close(parameter.grad, gradient)

    def test_empty_pool_is_a_failure_and_commutations_are_one_choice(self):
        empty = Decision([], torch.tensor([]), torch.tensor([]))
        project = SimpleNamespace(
            seed=3, first=[empty, empty], second=[[], []], outcomes=[]
        )
        metrics, rows = evaluate(Policy(), [project])
        self.assertEqual(len(rows), 2)
        self.assertEqual(metrics["success"], 0)
        self.assertEqual(metrics["greedy_reward"], -1)
        self.assertEqual(coverage([project])["first_histogram"], {0: 1})
        rng = torch.Generator().manual_seed(3)
        self.assertEqual(
            trajectory(Policy(), project, 0, rng, True, 0.2),
            (None, -1.0, [None, None], [None, None]),
        )
        one = Decision([["route"]], torch.zeros(1), torch.zeros(1, 4))
        partial = SimpleNamespace(first=[one], second=[[empty]])
        logp, reward, choices, probabilities = trajectory(
            Policy(), partial, 0, rng, True, 0.2
        )
        self.assertEqual(
            (logp.item(), reward, choices, probabilities),
            (0.0, -1.0, [0, None], [1.0, None]),
        )
        self.assertEqual(
            action_key(["OP.derive_bore", "REL.sum", "S0", "S3"]),
            action_key(["OP.derive_bore", "REL.sum", "S3", "S0"]),
        )

    def test_pool_cannot_import_a_designers_bore_or_change_committed_history(self):
        history = [["OP.locate_crossing", "S0", "S2"]]
        seen = []

        class Kernel:
            def context(self, node, role=None):
                return penetration_context(
                    routes=[
                        dict(role="ballast", ref="S0", od="S1", crosses=["S2"]),
                        dict(role="service_water", ref="S3", od="S4", crosses=["S2"]),
                    ],
                    hosts=[dict(role="divider", ref="S2")],
                    requested_route=role or "",
                    requested_host="divider",
                    allowance="S5",
                    history=history,
                )

        class Decoder:
            def batch(self, contexts, temperature, seed):
                seen.extend(contexts)
                operands = ["S4", "S5"] if temperature == 0 else ["S5", "S4"]
                return [
                    dict(tokens=["OP.derive_bore", "REL.sum", *operands], ended=True)
                    for _ in contexts
                ]

        actions, receipts = collect(Decoder(), Kernel(), None, "OP.derive_bore", 9, 2)
        self.assertEqual(len(receipts), 6)
        self.assertEqual(actions, [["OP.derive_bore", "REL.sum", "S4", "S5"]])
        self.assertTrue(
            all(c[c.index("HISTORY") + 1 :] == ["EVENT", *history[0]] for c in seen)
        )
