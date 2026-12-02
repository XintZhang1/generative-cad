import unittest

from workflow_rank_pilot import checked_pool, rollouts


class TwoStageFixture:
    def context(self, role, history=()):
        return list(history)

    def verify_sequence(self, packets):
        complete = packets[-1] == {"tokens": ["OP.FINISH"], "ended": True}
        return {
            "status": "pass" if complete else "fail",
            "effect_key": "physical-site" if complete else None,
            "witness": {"scope": "fixture"},
        }


class BoundDecoder:
    def __init__(self, ended):
        self.ended = ended

    def batch(self, contexts, *, temperature, seed):
        return [
            {
                "tokens": ["OP.FINISH"]
                if history
                else ["OP.locate_crossing", "S1", "S2"],
                "ended": self.ended,
            }
            for history in contexts
        ]


class RankPilotTests(unittest.TestCase):
    def test_rollout_budget_never_inserts_a_finish(self):
        fixture = TwoStageFixture()
        for ended, budget, length, last in (
            (True, 1, 1, "OP.locate_crossing"),
            (False, 5, 1, "OP.locate_crossing"),
            (True, 5, 2, "OP.FINISH"),
        ):
            with self.subTest(ended=ended, budget=budget):
                paths = rollouts(BoundDecoder(ended), fixture, None, 4, 671, budget)
                self.assertEqual(len(paths), 4)
                for path in paths:
                    self.assertEqual(len(path), length)
                    self.assertEqual(path[-1]["tokens"][0], last)
                    self.assertIs(path[-1]["ended"], ended)

    def test_pool_counts_only_checked_effects_and_retains_failures(self):
        finish = {"tokens": ["OP.FINISH"], "ended": True}
        paths = [
            {"packets": [{"tokens": [name], "ended": True}, finish]}
            for name in ("A", "B")
        ]
        paths.append({"packets": [{"tokens": ["OP.FINISH"], "ended": False}]})
        candidates, order, checks, metrics = checked_pool(TwoStageFixture(), paths)
        self.assertEqual(metrics["draws"], 3)
        self.assertEqual(metrics["valid_draws"], 2)
        self.assertEqual(metrics["distinct_physical_effects"], 1)
        self.assertEqual(metrics["effect_frequencies"], {"physical-site": 2})
        self.assertEqual(checks[-1]["status"], "fail")
        self.assertEqual([c["id"] for c in candidates], order)

    def test_malformed_saved_packets_do_not_discard_the_valid_pool(self):
        packets = [{"tokens": ["OP.FINISH"], "ended": True}]
        malformed = [
            None,
            {},
            {"packets": None},
            {"packets": [{}]},
            {"packets": [{"tokens": ["bad", {"nested": []}], "ended": True}]},
        ]
        _, order, checks, metrics = checked_pool(
            TwoStageFixture(), [*malformed, {"packets": packets}]
        )
        self.assertEqual(metrics["malformed_draws"], len(malformed))
        self.assertEqual(metrics["token_distinct"], 1)
        self.assertEqual(
            [c["status"] for c in checks], ["fail"] * len(malformed) + ["pass"]
        )
        self.assertEqual(order, ["physical-site"])
