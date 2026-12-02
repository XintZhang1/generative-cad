import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from workflow_decoder import WorkflowDecoder
from workflow_relations import batch_bores
from workflow_runtime import (
    END,
    PAD,
    START,
    UNKNOWN,
    WorkflowPredictor,
    project_context,
)
from workflow_train import check_project_holdouts, encode_row


class WorkflowDecoderTests(unittest.TestCase):
    def test_project_holdout_spans_tasks_and_feedback(self):
        assembly = dict(family="cad-project-41", domain="assembly", split="train")
        for split in ("val", "test"):
            with self.subTest(split=split):
                preparation = {**assembly, "domain": "cae_prep", "split": split}
                with self.assertRaisesRegex(ValueError, "crosses data splits"):
                    check_project_holdouts([assembly, preparation], [])
                with self.assertRaisesRegex(ValueError, "held-out project"):
                    check_project_holdouts([preparation], [assembly])
        check_project_holdouts(
            [assembly, {**assembly, "domain": "cae_prep"}], [assembly]
        )

    def test_paired_arms_start_equal_when_feedback_introduces_a_new_symbol(self):
        context = ["TASK", "KERNEL", "S0", "HISTORY"]
        train = dict(
            split="train",
            domain="assembly",
            family="train-part",
            context=context,
            target=["S0"],
        )
        validation = {**train, "split": "val", "family": "validation-part"}
        feedback = {
            **train,
            "episode_id": "design-edit",
            "candidate_ended": True,
            "target": ["S1"],
            "rejected": ["S0"],
            "checks": {"chosen": {"status": "pass"}, "rejected": {"status": "fail"}},
        }
        words = [PAD, UNKNOWN, START, END, *context]
        architecture = dict(
            width=16, heads=2, layers=1, context=20, symbol_ids=[words.index("S0")]
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = WorkflowDecoder(len(words), **architecture)
            torch.save(
                dict(
                    weights=parent.state_dict(),
                    vocab=words,
                    architecture=architecture,
                    output_limit=4,
                ),
                root / "parent.pt",
            )
            (root / "rows").write_text(
                "\n".join(map(json.dumps, (train, validation))), encoding="utf8"
            )
            (root / "feedback").write_text(json.dumps(feedback), encoding="utf8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("workflow_cycle.py")),
                    "--device",
                    "cpu",
                    "--parent",
                    str(root / "parent.pt"),
                    "--data",
                    str(root / "rows"),
                    "--feedback",
                    str(root / "feedback"),
                    "--out",
                    str(root / "cycle"),
                    "--steps",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            cycle = json.loads((root / "cycle/cycle.json").read_bytes())
            for arm in ("control", "reviewed"):
                folder = root / "cycle" / arm
                self.assertEqual(
                    torch.load(folder / "best.pt", weights_only=True)["vocab"][-1], "S1"
                )
                report = json.loads((folder / "training.json").read_bytes())
                self.assertEqual(
                    report["starting_state_sha256"], cycle["starting_state_sha256"]
                )

    def test_learned_pointer_cannot_read_future_operands(self):
        torch.manual_seed(23)
        model = WorkflowDecoder(24, 32, 2, 4, 64, symbol_ids=[4, 5, 6]).eval()
        prefix = torch.tensor([[9, 4, 10, 5, 2], [10, 6, 8, 4, 2]])
        suffix = torch.tensor([[7, 4, 3], [7, 5, 3]])
        with torch.inference_mode():
            logits = model(torch.cat((prefix, suffix), 1))
            changed = model(torch.cat((prefix, suffix.flip(0)), 1))
            torch.testing.assert_close(
                changed[:, : prefix.shape[1]], logits[:, : prefix.shape[1]]
            )
            cached, kv = model.prefill(prefix)
            step, _ = model.decode_step(suffix[:, :1], kv)
            torch.testing.assert_close(cached, logits[:, 4])
            torch.testing.assert_close(step, logits[:, 5])

    def test_cache_causal_prefix_and_batch_greedy(self):
        torch.manual_seed(19)
        vocab = [PAD, UNKNOWN, START, END, "TASK", "KERNEL", "HISTORY", "S0", "S1"]
        model = WorkflowDecoder(len(vocab), 32, 2, 4, 32).eval()
        ids = torch.tensor([[4, 7, 5, 8, 6, 2]])
        with torch.inference_mode():
            cached, past = model.prefill(ids[:, :-1])
            logits = model(ids)
            torch.testing.assert_close(cached, logits[:, -2])
            step, _ = model.decode_step(ids[:, -1:], past)
            torch.testing.assert_close(step, logits[:, -1])
        engine = WorkflowPredictor(model, vocab, 32, "cpu", 4)
        prompts = [
            ["TASK", "KERNEL", "HISTORY"],
            ["TASK", "S0", "KERNEL", "S1", "HISTORY"],
        ]
        self.assertEqual(engine.batch(prompts), [engine.batch([p])[0] for p in prompts])

    def test_context_budget_preserves_early_task_and_kernel_without_future(self):
        seq = [
            "TASK",
            "task",
            "KERNEL",
            "observation",
            "HISTORY",
            "old",
            "new",
            "recent",
        ]
        self.assertEqual(
            project_context(seq, 7),
            ["TASK", "task", "KERNEL", "observation", "HISTORY", "new", "recent"],
        )
        self.assertEqual(
            project_context(seq, 7, ["KERNEL"]),
            ["TASK", "task", "KERNEL", "HISTORY", "old", "new", "recent"],
        )
        vocab = [PAD, UNKNOWN, START, END, *seq, "OP.cut", "S1", "S2"]
        lookup = {token: i for i, token in enumerate(vocab)}
        x, start, target, preference = encode_row(
            {"context": seq, "target": ["OP.cut", "S1"], "rejected": ["OP.cut", "S2"]},
            lookup,
            16,
            4,
        )
        self.assertEqual(x[start], lookup[START])
        self.assertEqual(target, [lookup[t] for t in ("OP.cut", "S1", END)])
        self.assertEqual(preference, (start + 1, lookup["S1"], lookup["S2"]))

    def test_batch_relations_preserve_independent_equal_dimensions(self):
        actions = [
            ["OP.derive_bore", "REL.sum", operand, "gap"]
            for operand in ("pipe_a", "pipe_b", "axis", "missing")
        ]
        bindings = {
            "pipe_a": [0.1, 0.11, 0.1],
            "pipe_b": [0.1, 0.1, 0.09],
            "gap": [0.01, 0.01, 0.01],
            "axis": [1, 1, 1],
        }
        admitted, values = batch_bores(
            actions,
            bindings,
            {"pipe_a": "length", "pipe_b": "length", "gap": "length", "axis": "scalar"},
        )
        self.assertEqual(admitted.tolist(), [True, True, False, False])
        np.testing.assert_allclose(values[:2], [[0.11, 0.12, 0.11], [0.11, 0.11, 0.10]])
        self.assertTrue(np.isnan(values[2:]).all())
