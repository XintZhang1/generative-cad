import random
import unittest

from workflow_runtime import decode_queue


class QueueSchedulingTests(unittest.TestCase):
    def test_bounded_lookahead_preserves_feedback_identity_and_seed(self):
        class Engine:
            def prompt(self, context):
                return context

            def batch(self, contexts, *, temperature, seed):
                self.calls.append(tuple(map(len, contexts)))
                rng = random.Random(seed)
                return [(c[0], rng.random() if temperature else None) for c in contexts]

        engine = Engine()
        engine.calls = []
        queue = [(i // 3, i % 3, {"context": [str(i)] + ["x"] * (i % 3)}) for i in range(19)]
        read = []

        def inputs():
            for item in queue:
                read.append(item)
                yield item

        def run():
            return decode_queue(engine, inputs(), 3, length_window=7, temperature=0.7, seed=81)

        pending = run()
        first = next(pending)
        self.assertEqual(len(read), 7)
        results = [first, *pending]
        self.assertEqual([request for request, _ in results], queue)
        self.assertEqual([proposal[0] for _, proposal in results], [str(i) for i in range(19)])
        self.assertTrue(all(len(set(group)) == 1 and len(group) <= 3 for group in engine.calls))
        self.assertEqual(results, list(run()))
