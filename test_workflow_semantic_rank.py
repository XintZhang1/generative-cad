import copy
import json
import unittest

from deepseek_api import TransientProviderError
from workflow_semantic_rank import rank_cases


class Judge:
    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def generate(self, task, instruction, payload):
        if task != "assist":
            raise AssertionError("Semantic ranking uses the low-effort assist role")
        self.calls.append(payload)
        return self.respond(payload["cases"])


def case(name):
    def proposal(key, status):
        return {
            "id": "private-" + key,
            "action": ["OP.align", "S" + key],
            "kernel": {
                "status": status,
                "scope": "analytic alignment",
                "observations": {"axis": key, "probes": [{"token_logprobs": [-12345]}]},
            },
            "expected": "hidden-gold",
            "logprob": -12345,
            "votes": 43210,
        }

    candidates = [
        proposal("1", "pass"),
        proposal("2", "unknown"),
        proposal("3", "fail"),
        proposal("4", "pass"),
    ]
    return {
        "id": name,
        "task": {
            "intent": "align on the fourth axis",
            "expected_action": "hidden-gold",
        },
        "state": {"stage": "assembly", "local_score": 43210},
        "local_order": [c["id"] for c in candidates],
        "candidates": candidates,
    }


def by_axis(tasks):
    return {
        "cases": [
            {
                "case": task["case"],
                "ranking": [
                    c["id"]
                    for c in sorted(
                        task["candidates"],
                        key=lambda c: c["observations"]["axis"],
                        reverse=True,
                    )
                ],
            }
            for task in reversed(tasks)
        ]
    }


class SemanticsTests(unittest.TestCase):
    def test_id_only_ranking_with_scoped_witness_and_local_fallback(self):
        task = case("private-file-A")
        judge = Judge(by_axis)
        before = copy.deepcopy(task)
        (result,) = rank_cases([task], judge, seed=81)
        self.assertEqual(result["ranking"], ["private-4", "private-1"])
        self.assertEqual(result["selected"], "private-4")
        self.assertEqual(result["source"], "deepseek")
        self.assertEqual(
            result["excluded"], {"private-2": "unknown", "private-3": "fail"}
        )
        wire = json.dumps(judge.calls)
        for secret in (
            "private-",
            "S2",
            "S3",
            "hidden-gold",
            "votes",
            "-12345",
            "43210",
            "local_order",
        ):
            self.assertNotIn(secret, wire)
        self.assertEqual(task, before)
        (offline,) = rank_cases([task])
        self.assertEqual(
            (offline["selected"], offline["source"]), ("private-1", "local")
        )
        task["candidates"].reverse()
        task["local_order"].reverse()
        rank_cases([task], judge, seed=81)
        self.assertEqual(judge.calls[0], judge.calls[1])

    def test_single_call_batches_cases_and_can_abstain(self):
        def respond(tasks):
            response = by_axis(tasks)
            response["cases"][0]["ranking"] = []
            return response

        active, other, excluded = case("A"), case("B"), case("C")
        for proposal in excluded["candidates"]:
            proposal["kernel"]["status"] = "unknown"
        judge = Judge(respond)
        one, two, three = rank_cases([active, other, excluded], judge)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(len(judge.calls[0]["cases"]), 2)
        self.assertEqual((one["selected"], one["source"]), ("private-4", "deepseek"))
        self.assertEqual((two["selected"], two["source"]), (None, "deepseek_abstain"))
        self.assertEqual((three["selected"], three["source"]), (None, "kernel_gate"))
        rank_cases([excluded], judge)
        self.assertEqual(len(judge.calls), 1)

    def test_invalid_explicit_status_fails_before_sending_a_batch(self):
        for bad_status in (None, False, 0, "", [], {}):
            with self.subTest(bad_status=bad_status):
                invalid = case("invalid")
                invalid["candidates"][0]["kernel"]["status"] = bad_status
                judge = Judge(lambda cases: {})
                with self.assertRaisesRegex(ValueError, "Unknown check status"):
                    rank_cases([case("valid"), invalid], judge)
                self.assertEqual(judge.calls, [])

    def test_foreign_duplicate_partial_or_edited_outputs_fall_back(self):
        for invalid in (
            {"case": "T1", "ranking": ["T2-C1", "T2-C2"]},
            {"case": "T1", "ranking": ["T1-C2", "T1-C2"]},
            {"case": "T1", "ranking": ["T1-C2"]},
            {"case": "T1", "ranking": ["T1-C2", "T1-C1"], "candidate": ["OP.new"]},
            {"case": "T1", "ranking": [{}, {}]},
            {"case": "T1", "ranking": None},
        ):
            with self.subTest(invalid=invalid):

                def respond(tasks):
                    first, second = reversed(by_axis(tasks)["cases"])
                    return {"cases": [invalid, second]}

                one, two = rank_cases([case("A"), case("B")], Judge(respond))
                self.assertEqual(
                    (one["source"], one["selected"]), ("local_fallback", "private-1")
                )
                self.assertEqual(
                    (two["source"], two["selected"]), ("deepseek", "private-4")
                )

    def test_network_and_missing_or_duplicate_replies_are_explicit(self):
        def offline(_):
            raise TransientProviderError("offline")

        for respond in (
            offline,
            lambda t: {},
            lambda t: {"cases": []},
            lambda t: {"cases": [{"case": "unknown", "ranking": []}]},
            lambda t: {"cases": [{"case": "T1", "ranking": []}] * 2},
        ):
            (result,) = rank_cases([case("task")], Judge(respond))
            self.assertEqual(result["source"], "local_fallback")
            self.assertEqual(result["selected"], "private-1")
            self.assertTrue(result["reason"])

    def test_reject_ambiguous_local_inputs_before_remote(self):
        judge = Judge(by_axis)
        for mutate in (
            lambda t: t["local_order"].pop(),
            lambda t: t["candidates"][1].update(id=t["candidates"][0]["id"]),
            lambda t: t["candidates"][0]["kernel"].update(status="looks_solid"),
        ):
            task = case("A")
            mutate(task)
            with self.assertRaises(ValueError):
                rank_cases([task], judge)
        with self.assertRaises(ValueError):
            rank_cases([case("A"), case("A")], judge)
        self.assertFalse(judge.calls)

    def test_empty_or_hidden_observations_are_unknown_while_zero_and_false_survive(
        self,
    ):
        passed = {"status": "pass", "scope": "shape probe"}
        empty = (
            None,
            {},
            passed,
            {**passed, "observations": None},
            {
                **passed,
                "observations": {"probes": [{}, [], {"Gold": "unseen"}, None, "  "]},
            },
            {**passed, "observations": [float("nan"), float("inf")]},
            {"status": "pass", "scope": "", "observations": {"gap": 0}},
        )
        proposals = [{"id": "missing", "action": ["OP.align"]}]
        for i, kernel in enumerate(empty):
            proposals.append({"id": str(i), "action": ["OP.align"], "kernel": kernel})
        rejected_ids = [p["id"] for p in proposals]
        for key, value in (("zero", 0), ("false", False)):
            proposals.append(
                {
                    "id": key,
                    "action": ["OP.align", key],
                    "kernel": {**passed, "observations": {"reading": value}},
                }
            )
        task = {
            "id": "mixed",
            "task": "inspect",
            "candidates": proposals,
            "local_order": [p["id"] for p in proposals],
        }

        def respond(tasks):
            for t in tasks:
                self.assertEqual(len(t["candidates"]), 2)
                self.assertCountEqual(
                    [type(c["observations"]["reading"]) for c in t["candidates"]],
                    [int, bool],
                )
            return {
                "cases": [
                    {"case": t["case"], "ranking": [c["id"] for c in t["candidates"]]}
                    for t in tasks
                ]
            }

        for provider in (None, Judge(respond)):
            one, two = rank_cases([task, {**task, "id": "mixed2"}], provider)
            for result in (one, two):
                self.assertEqual(
                    result["excluded"], dict.fromkeys(rejected_ids, "unknown")
                )
                self.assertCountEqual(result["ranking"], ["zero", "false"])
                self.assertEqual(result["source"], "deepseek" if provider else "local")


if __name__ == "__main__":
    unittest.main()
