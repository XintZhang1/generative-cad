import json
from pathlib import Path
import tempfile
import unittest

from cad_sequence import replay
from evidence import Evidence
from history import DesignError
from process_stage import stage_contract
from sequence_corpus import parse_program
from sequence_model import STOP
from sequence_runtime import SequenceService, checked_rollout, predict


STAGE = {
    "id": "establish_datum",
    "objective": "Build a workplane on the solid",
    "allowed_ops": ["faces", "workplane"],
    "exit": {"active_op": "workplane", "kernel_all": ["BODY.ONE_SOLID"]},
}


class DatumPolicy:
    def options(self, state):
        tip = state.document["history"][-1]
        selected = "workplane" if tip["op"] == "faces" else "faces"
        event = {"on": tip["id"], "id": "new_" + selected, "op": selected}
        if selected == "faces":
            event["args"] = [">Z"]
        return [
            (STOP, 0.8, None),
            (selected, 0.2, {"event": event, "bindings": {}, "relations": {}}),
        ]


class ProcessContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.service = SequenceService(
            policy=DatumPolicy(),
            evidence=Evidence(state_dir=self.temp.name, version="unversioned"),
        )
        self.doc = parse_program(
            "import cadquery as cq\nresult=cq.Workplane().box(12,10,8)"
        )

    def test_native_stage_precedes_cap_and_keeps_prefix(self):
        initial = replay(self.doc)
        result, actions, _, _, reason = checked_rollout(
            self.service, initial, stage=STAGE, horizon=2
        )
        self.assertEqual(reason, "stage_complete")
        self.assertEqual([x["op"] for x in actions], ["faces", "workplane"])
        self.assertEqual(result.document["history"][:2], initial.document["history"])
        self.assertEqual(checked_rollout(self.service, result, stage=STAGE)[1], [])
        self.assertEqual(
            checked_rollout(self.service, initial, stage=STAGE, horizon=1)[-1],
            "horizon",
        )
        self.assertEqual(checked_rollout(self.service, initial)[-1], "finish")

    def test_runtime_stage_cannot_cross_or_guess_binding(self):
        initial = replay(self.doc)
        impossible = {**STAGE, "allowed_ops": ["constrain"]}
        _, selected, first, _, stop = checked_rollout(
            self.service, initial, stage=impossible
        )
        self.assertEqual((selected, first, stop), ([], [], "no_verified_continuation"))
        waiting = {**STAGE, "required_bindings": ["clearance"]}
        _, selected, _, trace, stop = checked_rollout(
            self.service, initial, stage=waiting
        )
        self.assertEqual(
            (selected, stop, trace[-1]["stage"]["unbound"]),
            ([], "needs_binding", ["clearance"]),
        )
        with self.assertRaises(DesignError):
            stage_contract({**STAGE, "exit": {"unknown": True}})

    def test_local_stage_plan_and_unbound_input(self):
        plan = {
            "process_stage": {**STAGE, "exit": {"active_op": "box"}},
            "relation_focus": {},
        }
        data = {**self.doc, "stage_plan": plan, "process_planning": "auto"}
        result = predict(data, self.temp.name, service=self.service)
        self.assertEqual(
            (result["stop_reason"], result["executed_actions"]), ("stage_complete", 0)
        )
        directory = Path(result["directory"])
        self.assertEqual(json.loads((directory / "stage-plan.json").read_text()), plan)
        self.assertEqual(
            json.loads((directory / "simplified.json").read_text())["stage_plan"], plan
        )
        broken = {**self.doc, "bindings": {k: None for k in self.doc["bindings"]}}
        waiting = predict(broken, self.temp.name, service=self.service, stage=STAGE)
        self.assertEqual(waiting["stop_reason"], "needs_binding")
        self.assertFalse(waiting["prefix_replayed"])
        self.assertTrue(waiting["unbound"])


if __name__ == "__main__":
    unittest.main()
