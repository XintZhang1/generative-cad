"""Regressions for symbolic binding, CAD equivalence, causal inference and normal desktop entry points."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest

import torch
from kernel import difference, replay
from history import DesignError
from run import EXAMPLE, Engine, accepted
from symbolic import NeedValues, as_document, commands, language, numeric_events, simplified, value


class SymbolicCAD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.source = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_values_and_names_are_invisible_to_decoder(self):
        d = as_document(self.source)
        ops, s, _ = simplified(d)
        renamed = json.loads(json.dumps(self.source).replace("Xfix", "horizontal_fixing_offset"))
        for n in renamed["bindings"]:
            renamed["bindings"][n] *= 2
        d2 = as_document(renamed)
        ops2, s2, _ = simplified(d2)
        tokens = language(d, ops)[0]
        self.assertEqual(tokens, language(d2, ops2)[0])
        self.assertAlmostEqual(s2.volume / s.volume, 8, places=7)
        self.assertEqual(
            self.engine.policy.rank(tokens, commands(ops)),
            self.engine.policy.rank(language(d2, ops2)[0], commands(ops2)),
        )

    def test_unbound_is_a_symbolic_result(self):
        d = deepcopy(self.source)
        del d["bindings"]["Rhub"]
        a = self.engine.analyze(d)
        f = self.engine.forecast(a)
        self.assertEqual(f.unbound, ["Rhub"])
        self.assertIsNone(f.final_state)
        self.assertEqual(a.candidates[0][0]["operation"]["radius"], "$Rhub")

    def test_projection_reuse_tracks_shape_and_camera(self):
        import numpy as np
        from rendering import triangles

        calls=[]
        def counted(shape):
            calls.append(1)
            return triangles(shape)
        engine=Engine(tessellate=counted)

        a = engine.analyze(self.source)
        f = engine.forecast(a)
        first, _ = engine.frames(a, f, size=72, steps=1)
        first_calls=len(calls)
        snapshot = engine.last_projection
        again, _ = engine.frames(a, f, size=72, steps=1)
        self.assertIs(engine.last_projection, snapshot)
        self.assertEqual(len(calls),first_calls)
        np.testing.assert_array_equal(first["current"], again["current"])
        engine.frames(a, f, size=72, azimuth=20, steps=1)
        self.assertIsNot(engine.last_projection, snapshot)
        engine.frames(a, f, size=72, steps=1)
        changed = deepcopy(self.source)
        changed["bindings"]["T"] *= 1.5
        b = engine.analyze(changed)
        image, _ = engine.frames(b, engine.forecast(b), size=72, steps=1)
        self.assertFalse(np.array_equal(image["current"], first["current"]))

    def test_dependency_cycle_and_multiple_unknowns(self):
        d = as_document(self.source)
        d["relations"] = {"A": {"kind": "midpoint", "args": ["B", "C"]}}
        with self.assertRaises(NeedValues) as e:
            value(d, "$A")
        self.assertEqual(e.exception.names, ["B", "C"])
        d["relations"]["B"] = {"kind": "half", "args": ["A"]}
        with self.assertRaisesRegex(DesignError, "Cyclic"):
            value(d, "$A")

    def test_independent_holes_survive_grouping_and_edit(self):
        d = as_document(self.source)
        ops, _, proof = simplified(d)
        self.assertTrue(proof["equivalent"])
        self.assertEqual([op["op"] for op in ops], ["plate", "holes"])
        edit = {"op": "edit", "target": "left_front", "radius": "$Rother"}
        d["bindings"]["Rother"] = d["bindings"]["Rfix"] + 1
        left = {**d, "history": [*d["history"], edit]}
        right = {**d, "history": [*ops, edit]}
        named, a, _ = simplified(left)
        _, b, _ = simplified(right)
        self.assertTrue(difference(a.shape, b.shape)["equivalent"])
        self.assertIn("R_INDEPENDENT", language(left, named)[0])

    def test_legacy_equal_literals_stay_independent(self):
        d = as_document(numeric_events(self.source, self.source["history"]))
        ops, _, _ = simplified(d)
        tokens, _ = language(d, ops)
        self.assertIn("FREE_LAYOUT", tokens)
        self.assertIn("R_INDEPENDENT", tokens)

    def test_forecast_matches_the_dimensioned_reference_drawing(self):
        a = self.engine.analyze(self.source)
        forecast = self.engine.forecast(a)
        self.assertEqual(forecast.stop_reason, "model_finish")
        self.assertEqual([c["action"] for c in forecast.actions], ["boss", "bore"])
        ops = numeric_events(self.source, a.ops)
        ops.extend(
            [
                {"op": "boss", "id": "hub", "x": 0, "y": 0, "radius": 14, "height": 9},
                {"op": "bore", "id": "shaft", "on": "hub", "radius": 7},
            ]
        )
        self.assertTrue(difference(forecast.final_state.shape, replay(ops).shape)["equivalent"])
        changed = deepcopy(self.source)
        changed["bindings"]["T"] = 12
        changed["bindings"]["Rhub"] = 20
        newer = self.engine.forecast(self.engine.analyze(changed))
        doc = as_document(changed)
        for step in newer.actions:
            doc = accepted(doc, step)
        materialized = numeric_events(doc, newer.operations)
        self.assertEqual((materialized[-2]["height"], materialized[-1]["radius"]), (12, 10))

    def test_causal_attention_has_no_future_visibility(self):
        model = self.engine.policy
        d = model.word.weight.device
        ids = torch.tensor(
            [model.ids(["BOS_PUBLIC", "SKETCH", "REGION", "R0", "END_SKETCH", "EXTRUDE"])], device=d
        )
        with torch.inference_mode():
            short, long = model(ids[:, :4]), model(ids)
        torch.testing.assert_close(short, long[:, :4], rtol=0.002, atol=0.002)

    def test_native_editor_adopt_undo_save_reload_and_unbound(self):
        import tkinter as tk
        from workbench import Workbench
        from kernel import read_step

        root = tk.Tk()
        root.withdraw()
        class Dialogs:
            path = ""
            def asksaveasfilename(self, **options):
                return self.path
            askopenfilename = asksaveasfilename
        dialogs = Dialogs()
        ui = Workbench(root, self.engine, dialogs=dialogs, fields=lambda *args: {"L":"80","W":"60","T":"10"})

        def ready():
            end = time.monotonic() + 20
            while time.monotonic() < end:
                root.update()
                if ui.forecast is not None:
                    return
                time.sleep(0.015)
            self.fail(ui.status.get())

        try:
            ready()
            ui.accept()
            ready()
            self.assertEqual(len(ui.analysis.events), 8)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "part.json"
                dialogs.path=str(path)
                ui.save_history()
                self.assertIn("bindings", json.loads(path.read_text(encoding="utf-8")))
                ui.undo_operation()
                ready()
                self.assertEqual(len(ui.analysis.events), 7)
                ui.load_history()
                ready()
                step = Path(tmp) / "current.step"
                dialogs.path=str(step)
                ui.export_current()
                self.assertTrue(difference(read_step(step), ui.analysis.state.shape)["equivalent"])
            ui.new_plate()
            ready()
            self.assertEqual(len(ui.analysis.events), 1)
            ui.rotate(20)
            ready()
            if ui.forecast.unbound:
                self.assertIsNone(ui.forecast.final_state)
        finally:
            ui.close()


if __name__ == "__main__":
    unittest.main()
