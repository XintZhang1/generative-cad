from copy import deepcopy
from types import SimpleNamespace
import unittest

from history import DesignError
from stage_planning import create_plan, project


class StagePlannerTests(unittest.TestCase):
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
