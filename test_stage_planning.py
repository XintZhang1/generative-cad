from copy import deepcopy
from types import SimpleNamespace
import unittest
import torch

from history import DesignError
from stage_planning import create_plan, project
from symbol_pointer import RelationPointer, collate


class StagePlannerTests(unittest.TestCase):
    def test_excluded_symbol_cannot_change_the_context_of_an_attended_symbol(self):
        model = RelationPointer(
            ["PAD", "UNK", "begin", "query", "source", "blind", "through"]
        ).eval()
        choices = [(0, -1, -1), (1, 0, -1)]

        def scores(hidden):
            batch = collate(
                [(["begin", "query"], [["source"], [hidden]], choices)],
                model.lookup,
                "cpu",
            )
            with torch.inference_mode():
                return model(*batch, source_mask=torch.tensor([[True, False]]))

        torch.testing.assert_close(scores("blind"), scores("through"))

    def current(self):
        return SimpleNamespace(
            document={
                "context": "Use 41.672 mm workshop stock for the mounting bracket.",
                "history": [
                    {"id": "base", "op": "box", "args": ["$width", "$width", "$wall"]}
                ],
                "bindings": {"width": 0.097315, "wall": 0.006127},
                "relations": {},
                "quantities": {"width": "length", "wall": "length"},
                "result": "base",
            },
            kernel_tokens=["STATE.VALID"],
        )

    def test_binding_change_preserves_every_model_input(self):
        a = self.current()
        b = deepcopy(a)
        b.document["bindings"] = {"width": 0.124897, "wall": 0.003577}
        left, aliases, _ = project(a)
        self.assertEqual(left, project(b)[0])
        self.assertNotIn("41.672", left["task"])
        self.assertEqual(
            left["prefix"]["history"][0]["args"][0], "$" + aliases["width"]
        )
        self.assertEqual(left["symbol_catalog"][aliases["width"]]["status"], "bound")

        def walk(obj):
            if isinstance(obj, dict):
                return any(walk(v) for v in obj.values())
            if isinstance(obj, list):
                return any(walk(v) for v in obj)
            return type(obj) in (float, int)

        self.assertFalse(walk(left))

    def test_rejects_invented_numeric_parameter(self):
        class Proposal:
            def generate(self, *args):
                return {
                    "process_stage": {
                        "id": "drill",
                        "objective": "drill a hole",
                        "allowed_ops": ["hole"],
                        "exit": {"active_op": "hole"},
                        "required_bindings": [3.0],
                    },
                    "relation_focus": {
                        "target_symbols": [],
                        "source_roles": [],
                        "operators": [],
                    },
                }

        with self.assertRaises(DesignError):
            create_plan(self.current(), Proposal())
