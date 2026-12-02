import random
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from workflow_proposal_pool import benchmark, canonical_action, counts, generate_pool


class RecordingDecoder:
    def __init__(self):
        self.calls = []

    def batch(self, contexts, *, temperature, seed):
        self.calls.append((contexts, temperature, seed))
        rng = random.Random(seed)
        cases = [
            {"ended": True, "tokens": ["OP.derive_bore", "REL.sum", "S0", "S1"]},
            {"ended": True, "tokens": ["OP.derive_bore", "REL.sum", "S1", "S0"]},
            {"ended": False, "tokens": ["OP.FINISH"]},
            {"ended": True, "tokens": []},
            {"ended": True, "tokens": ["TASK"]},
        ]
        return [
            cases[rng.randrange(len(cases))] if temperature else cases[0]
            for _ in contexts
        ]


class ProposalPoolTests(unittest.TestCase):
    def test_benchmark_requires_fresh_destination_and_valid_budget(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "run"
            args = Namespace(
                out=folder, per_domain=1, draws=0, temperatures=(1.0,), batch_size=1
            )
            with self.assertRaises(ValueError):
                benchmark(args)
            self.assertFalse(folder.exists())
            folder.mkdir()
            (folder / "sampling.json").write_bytes(b'{"frozen":true}')
            (folder / "compact-pools.jsonl").write_bytes(b'{"original":"candidate"}\n')
            original = {p.name: p.read_bytes() for p in folder.iterdir()}
            args.draws = 2
            with self.assertRaises(FileExistsError):
                benchmark(args)
            self.assertEqual(
                {p.name: p.read_bytes() for p in folder.iterdir()}, original
            )

    def test_aliases_keep_separate_reference_roles(self):
        summed = ["OP.derive_bore", "REL.sum", "S3", "S4"]

        def reverse(xs):
            return xs[:-2] + xs[-2:][::-1]

        self.assertEqual(canonical_action(summed), canonical_action(reverse(summed)))
        for action in (
            ["OP.locate_crossing", "S3", "S4"],
            ["OP.derive_bore", "REL.difference", "S3", "S4"],
            ["OP.derive_bore", "REL.sum", "TASK", "S3"],
        ):
            self.assertNotEqual(
                canonical_action(action), canonical_action(reverse(action))
            )

    def test_identical_prompt_and_counted_ended_actions_only(self):
        context = ["TASK", "sample", "KERNEL", "observation", "HISTORY"]
        engine = RecordingDecoder()
        kwargs = dict(draws=37, temperatures=(0.8, 1.4), seed=173, batch_size=4)
        pool = generate_pool(engine, context, **kwargs)
        self.assertEqual(pool, generate_pool(RecordingDecoder(), context, **kwargs))
        self.assertTrue(
            all(c == context for batch, _, _ in engine.calls for c in batch)
        )
        self.assertEqual(len(pool["packets"]), 37)
        self.assertEqual(sum(p["temperature"] == 0.8 for p in pool["packets"]), 18)
        self.assertEqual(len(pool["candidates"]), 1)
        (candidate,) = pool["candidates"]
        self.assertEqual(
            candidate["draw_indices"],
            [
                i
                for i, p in enumerate(pool["packets"])
                if p["ended"] and p["tokens"][:1] == ["OP.derive_bore"]
            ],
        )
        self.assertTrue(any(not p["ended"] for p in pool["packets"]))
        self.assertEqual(candidate["count"], len(candidate["draw_indices"]))
        self.assertEqual(counts(pool, ["OP.FINISH"])["reference_in_pool"], 0)
        self.assertEqual(
            counts(pool, ["OP.derive_bore", "REL.sum", "S1", "S0"])[
                "greedy_reference_match"
            ],
            1,
        )

    def test_greedy_only_and_invalid_schedules(self):
        engine = RecordingDecoder()
        self.assertEqual(
            len(generate_pool(engine, [], draws=1, temperatures=())["packets"]), 1
        )
        for kwargs in (
            dict(draws=0),
            dict(batch_size=0),
            dict(temperatures=()),
            dict(temperatures=[float("nan")]),
            dict(temperatures=[0.0]),
        ):
            with self.assertRaises(ValueError):
                generate_pool(engine, [], **kwargs)
