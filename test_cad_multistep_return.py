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
        first = Decision([["a"], ["b"]], torch.zeros(2), torch.eye(4)[:2])
        second = Decision([["c"], ["d"]], torch.zeros(2), torch.eye(9)[:2])
        outcomes = [
            [dict(finished=j == 1, service="ballast") for j in range(2)]
            for i in range(2)
        ]
        project = SimpleNamespace(
            first=[first, first],
            second=[[second, second], [second, second]],
            outcomes=outcomes,
        )
        for two_steps in (False, True):
            policy = Policy()
            logp, reward, (i, j) = trajectory(
                policy, project, 0, torch.Generator().manual_seed(7), two_steps, 0.2
            )
            self.assertIsNotNone(i)
            self.assertEqual(reward, 1.0 if j == 1 else -1.0)
            (-reward * logp).backward()
            self.assertGreater(policy.route.grad.abs().sum(), 0)
            if two_steps:
                self.assertGreater(policy.bore.grad.abs().sum(), 0)
            else:
                self.assertIsNone(policy.bore.grad)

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
