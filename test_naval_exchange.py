import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cadquery as cq
import ezdxf

from naval_exchange_audit import (
    profile_match,
    same_counts_and_bounds,
    signatures,
    surface_witnesses,
    world_deviation,
)
from naval_frame_fabrication import fabrication_inputs
from test_naval_project import scaled_station


class ExchangeTests(unittest.TestCase):
    def test_same_envelope_substitute_with_correct_bore(self):
        outline = [(0, 0), (80, 0), (100, 18), (100, 60), (0, 60)]
        wrong = [(0, 0), (100, 0), (100, 60), (0, 60)]
        wire = cq.Wire.makePolygon([(x, y, 0) for x, y in outline], close=True)
        hole = cq.Wire.makeCircle(8, (20, 20, 0), (0, 0, 1))
        for pts, expected in (
            (outline, True),
            (wrong, False),
            ([(100 - x, y) for x, y in outline], False),
        ):
            drawing = ezdxf.new().modelspace()
            drawing.add_lwpolyline(pts, close=True)
            self.assertEqual(profile_match([wire], drawing, False)["passed"], expected)
            drawing.add_circle((20, 20), 8)
            self.assertEqual(
                profile_match([wire, hole], drawing, False)["passed"], expected
            )

    def test_same_envelope_and_volume_wrong_occurrence(self):
        body = (
            cq.Workplane("XY")
            .box(100, 100, 20)
            .faces(">Z")
            .workplane()
            .center(25, 13)
            .hole(8)
            .val()
        )
        a = surface_witnesses(body)
        for other in (body.mirror("YZ"), body.rotate((0, 0, 0), (0, 0, 1), 180)):
            self.assertTrue(same_counts_and_bounds(signatures(body), signatures(other)))
            self.assertFalse(world_deviation(a, surface_witnesses(other))["passed"])
        self.assertTrue(world_deviation(a, surface_witnesses(body))["passed"])

    def test_fabrication_uses_quantity_types_on_disk(self):
        drawing, program = scaled_station()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "program.json").write_text(json.dumps(program))
            (root / "local_input.json").write_text(json.dumps(drawing))
            bindings, ops = fabrication_inputs(root)
        self.assertAlmostEqual(ops[0][3]["x"], bindings["station_alpha"])


if __name__ == "__main__":
    unittest.main()
