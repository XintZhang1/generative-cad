import unittest

from cad_cpu_loop import walk
from cad_kernel_loop import CompileFailure, NativePassage, PassageSession
from cad_loop_learning_study import CalibrationPlate
from cad_ref_compiler import ReferenceCompiler
from workflow_design_fixture import DesignFixture, load_fixture
from workflow_native_eval import ROOT


def packet(*tokens):
    return {"tokens": list(tokens), "ended": True}


class CalibrationSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = NativePassage(
            DesignFixture("calibration", CalibrationPlate(seed=37))
        )

    def setUp(self):
        self.session = PassageSession(self.kernel)
        scene = self.kernel.scene
        self.route, self.od = scene.route_symbols["ballast"]
        self.other, self.other_od = scene.route_symbols["service_water"]
        self.locate = packet("OP.locate_crossing", self.route, scene.host)
        self.bore = packet("OP.derive_bore", "REL.sum", self.od, scene.allowance_symbol)
        self.cut = packet("OP.cut_passage", scene.host, self.route)

    def test_native_cut_changes_the_following_kernel_prompt(self):
        base = self.session.current
        located = self.session.prepare(base, self.locate)
        sized = self.session.prepare(located, self.bore)
        cut = self.session.prepare(sized, self.cut)
        finished = self.session.prepare(cut, packet("OP.FINISH"))

        self.assertIs(self.session.current, base)
        before = ReferenceCompiler(self.kernel.context(sized))
        after = ReferenceCompiler(self.kernel.context(cut))
        self.assertEqual(
            before.allowed(["OP.locate_crossing"]), {self.route, self.other}
        )
        self.assertEqual(after.allowed(["OP.locate_crossing"]), {self.other})
        self.assertEqual(dict(base.material), {self.route: True, self.other: True})
        self.assertEqual(dict(cut.material), {self.route: False, self.other: True})
        self.assertGreater(cut.cylinders, base.cylinders)
        self.assertLess(cut.volume_mm3, base.volume_mm3)
        self.assertEqual(
            set(cut.passed_edits), {"current", "selected_od", "other_od", "shift_host"}
        )
        self.assertTrue(finished.finished)
        self.assertFalse(cut.finished)
        with self.assertRaisesRegex(CompileFailure, "CACHE_SELECTION_STALE"):
            self.session.choose(finished)
        self.assertIs(self.session.apply_user_action(self.locate["tokens"]), located)
        for child in (sized, cut, finished):
            self.session.choose(child)
        with self.assertRaisesRegex(CompileFailure, "COMPILER_STAGE_CLOSED"):
            self.session.apply_user_action(["OP.FINISH"])

    def test_rejected_submission_and_stale_tickets_cannot_move_the_document(self):
        base = self.session.current
        located = self.session.prepare(base, self.locate)
        old_child = self.session.prepare(located, self.bore)
        self.assertIs(self.session.prepare(located, self.bore), old_child)
        with self.assertRaisesRegex(CompileFailure, "UNFINISHED"):
            self.session.prepare(located, {**self.bore, "ended": False})
        with self.assertRaisesRegex(CompileFailure, "KERNEL_ACTION_PRECONDITION"):
            self.session.apply_user_action(self.cut["tokens"])
        self.assertIs(self.session.current, base)
        self.assertNotIn((tuple(self.cut["tokens"]),), self.session.nodes)

        self.session.choose(located)
        edited = self.session.edit(station=base.view.station + 0.05)
        self.assertEqual(edited.steps, located.steps)
        self.assertNotEqual(edited.view.revision, located.view.revision)
        self.assertNotIn(old_child.steps, self.session.nodes)
        with self.assertRaisesRegex(CompileFailure, "CACHE_SELECTION_STALE"):
            self.session.choose(old_child)
        with self.assertRaisesRegex(CompileFailure, "CACHE_STALE_PARENT"):
            self.session.prepare(located, self.bore)
        with self.assertRaises(ValueError):
            self.session.edit(diameters={"ballast": float("nan")})
        self.assertIs(self.session.current, edited)
        fresh_child = self.session.apply_user_action(self.bore["tokens"])
        self.assertEqual(old_child.steps, fresh_child.steps)
        self.assertEqual(fresh_child.view, edited.view)

    def test_failed_or_accepted_history_edit_is_atomic(self):
        scene = self.kernel.scene
        for p in (self.locate, self.bore, self.cut):
            self.session.apply_user_action(p["tokens"])
        old_cut = self.session.current
        old_finish = self.session.prepare(old_cut, packet("OP.FINISH"))
        with self.assertRaises(CompileFailure):
            self.session.revise_action(0, ["OP.locate_crossing", "S123", scene.host])
        self.assertIs(self.session.current, old_cut)
        self.assertIs(self.session.prepare(old_cut, packet("OP.FINISH")), old_finish)

        new_location = ["OP.locate_crossing", self.other, scene.host]
        edited = self.session.revise_action(0, new_location)
        self.assertEqual(edited.steps, (tuple(new_location),))
        self.assertNotEqual(edited.view.revision, old_cut.view.revision)
        self.assertNotIn(old_finish.steps, self.session.nodes)
        self.assertEqual(dict(edited.material), {self.route: True, self.other: True})
        with self.assertRaisesRegex(CompileFailure, "CACHE_SELECTION_STALE"):
            self.session.choose(old_finish)
        self.session.apply_user_action(
            ["OP.derive_bore", "REL.sum", self.other_od, scene.allowance_symbol]
        )
        new_cut = self.session.apply_user_action(
            ["OP.cut_passage", scene.host, self.other]
        )
        self.assertEqual(dict(new_cut.material), {self.route: True, self.other: False})
        self.assertTrue(self.session.apply_user_action(["OP.FINISH"]).finished)

    def test_injected_generator_repairs_native_rejection_at_the_diagnosed_prefix(self):
        # Only the proposal source is scripted. The cut, differential edit and
        # feedback observations run on the same OCCT section as production.
        base = self.session.current
        wrong = packet(
            "OP.derive_bore",
            "REL.sum",
            self.other_od,
            self.kernel.scene.allowance_symbol,
        )
        calls = []

        def propose(engine, context, compiler, *, feedback, **kwargs):
            history = context[context.index("HISTORY") + 1 :]
            if not history:
                candidate = self.bore if feedback else wrong
            elif history.count("EVENT") == 1:
                candidate = self.locate
            elif history.count("EVENT") == 2:
                candidate = self.cut
            else:
                candidate = packet("OP.FINISH")
            self.assertEqual(compiler.check(candidate)["status"], "ok")
            calls.append((tuple(history), tuple(feedback)))
            return candidate

        branch, result = walk(
            None,
            self.session,
            base,
            "ballast",
            decode_action=propose,
            mode="repair",
            attempts=2,
            horizon=4,
        )
        self.assertIs(self.session.current, base)
        self.assertTrue(result["intent_pass"])
        self.assertEqual([e["outcome"] for e in result["events"]].count("rejected"), 1)
        failure = next(e for e in result["events"] if e["outcome"] == "rejected")
        self.assertEqual(failure["rewind"], 0)
        self.assertEqual(failure["diagnostic"]["code"], "KERNEL_EDIT_CHECK_FAILED")
        self.assertEqual([h for h, f in calls if f], [()])
        self.assertIn(self.od, next(f for _, f in calls if f))
        expected = tuple(
            tuple(p["tokens"])
            for p in (self.bore, self.locate, self.cut, packet("OP.FINISH"))
        )
        self.assertEqual(branch[-1].steps, expected)
        self.assertNotIn(
            (
                tuple(wrong["tokens"]),
                tuple(self.locate["tokens"]),
                tuple(self.cut["tokens"]),
            ),
            self.session.nodes,
        )


@unittest.skipUnless(
    (ROOT / "data/ship-kcs/NAPA-OHCM_MID-SHIP-V286.zip").is_file(),
    "requires the public NAPA transverse deck-beam web",
)
class NAPASessionTests(CalibrationSessionTests):
    @classmethod
    def setUpClass(cls):
        cls.kernel = NativePassage(load_fixture("napa"))


if __name__ == "__main__":
    unittest.main()
