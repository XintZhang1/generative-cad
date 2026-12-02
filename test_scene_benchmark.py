"""Independent CAD solids for evaluator regression tests. No provider is used."""

import unittest

import cadquery as cq

from scene_benchmark import scenes, score


def boat_reference(deckhouse_x, clearance=0):
    """Test drawing in millimetres; the two solids have no feature names."""
    hull = (
        cq.Workplane("XY")
        .polyline([(-120, -40), (60, -40), (120, 0), (60, 40), (-120, 40)])
        .close()
        .extrude(32)
        .val()
    )
    cabin = cq.Solid.makeBox(62, 45, 31, (deckhouse_x - 31, -22.5, 32 + clearance))
    return cq.Compound.makeCompound([hull, cabin])


def glider_reference(half_span, root_chord, tip_chord, sweep, tail_level):
    fuselage = cq.Solid.makeBox(200, 32, 36, (-100, -16, 0))
    main = cq.Solid.makeBox(46, 220, 5, (-23, -110, 27.5))
    outline = [
        (-70 + root_chord / 2, 0),
        (-70 - sweep + tip_chord / 2, half_span),
        (-70 - sweep - tip_chord / 2, half_span),
        (-70 - root_chord / 2, 0),
        (-70 - sweep - tip_chord / 2, -half_span),
        (-70 - sweep + tip_chord / 2, -half_span),
    ]
    tail = (
        cq.Workplane("XY", origin=(0, 0, tail_level))
        .polyline(outline)
        .close()
        .extrude(3)
        .val()
    )
    return fuselage.fuse(main, tail)


class SceneBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.cases = {case["id"]: case for case in scenes()}

    def test_same_shape_switches_result_when_deckhouse_requirement_reverses(self):
        for center, expected, other in (
            (48, "boat_forward", "boat_aft"),
            (-48, "boat_aft", "boat_forward"),
        ):
            with self.subTest(expected=expected):
                shape = boat_reference(center)
                positive = score(self.cases[expected], shape)
                negative = score(self.cases[other], shape)
                self.assertTrue(positive["passed"], positive["checks"])
                self.assertFalse(negative["passed"])
                for result in (positive, negative):
                    self.assertAlmostEqual(
                        result["checks"]["deckhouse_center_x_m"]["observed"],
                        center / 1000,
                        delta=0.002,
                    )
                self.assertFalse(negative["checks"]["deckhouse_center_x_m"]["passed"])

    def test_box_with_exact_outer_dimensions_fails_bow_and_deckhouse(self):
        shape = cq.Solid.makeBox(240, 80, 63, (-120, -40, 0))
        result = score(self.cases["boat_forward"], shape)
        self.assertFalse(result["passed"])
        checks = result["checks"]
        for dimension in ("length", "width", "height"):
            self.assertTrue(checks[f"overall_{dimension}_m"]["passed"])
        self.assertFalse(checks["tapered_bow"]["passed"])
        self.assertFalse(checks["deckhouse_length_m"]["passed"])

    def test_every_brief_rejects_a_plain_cube(self):
        cube = cq.Solid.makeBox(80, 80, 80, (-40, -40, 0))
        for case_id, case in self.cases.items():
            with self.subTest(case=case_id):
                self.assertFalse(score(case, cube)["passed"])

    def test_detached_deckhouse_fails_contact(self):
        result = score(self.cases["boat_forward"], boat_reference(48, clearance=1))
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["components_touch"]["passed"])

    def test_enclosed_deckhouse_cavity_fails_solid_cross_sections(self):
        # Keep the roof, floor and all outside dimensions; leave 4 mm walls.
        reference = boat_reference(48)
        cavity = cq.Solid.makeBox(54, 37, 23, (21, -18.5, 36))
        hollow = reference.cut(cavity)
        result = score(self.cases["boat_forward"], hollow)
        checks = result["checks"]
        self.assertTrue(checks["valid_positive_solids"]["passed"])
        self.assertTrue(checks["components_touch"]["passed"])
        for axis in ("length", "width", "height"):
            self.assertTrue(checks[f"overall_{axis}_m"]["passed"])
        self.assertFalse(result["passed"])
        self.assertFalse(checks["deckhouse_length_m"]["passed"])
        self.assertFalse(checks["deckhouse_width_m"]["passed"])

    def test_swept_tapered_tail_is_measured_at_its_actual_height(self):
        for level in (5, 24):
            with self.subTest(level=level):
                result = score(
                    self.cases["plane_high"], glider_reference(40, 32, 20, 11, level)
                )
                self.assertTrue(result["passed"], result["checks"])
                for side in ("left", "right"):
                    checks = result["checks"]
                    self.assertAlmostEqual(
                        checks[side + "_tail_semispan_m"]["observed"], 0.040, places=5
                    )
                    inner, outer = checks[side + "_tail_chords_m"]["observed"]
                    self.assertGreater(inner, outer)

    def test_narrow_tail_rejected_with_unchanged_glider_envelope(self):
        for span, chord, failed in ((40, 13, "chords"), (29, 30, "semispan")):
            with self.subTest(span=span, chord=chord):
                shape = glider_reference(span, chord, chord, 0, 20)
                result = score(self.cases["plane_high"], shape)
                self.assertFalse(result["passed"])
                checks = result["checks"]
                for axis in ("length", "width", "height"):
                    self.assertTrue(checks[f"overall_{axis}_m"]["passed"])
                for side in ("left", "right"):
                    self.assertFalse(checks[f"{side}_tail_{failed}_m"]["passed"])


if __name__ == "__main__":
    unittest.main()
