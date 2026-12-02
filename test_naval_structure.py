from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cadquery as cq
import ezdxf

from naval_structure import (
    bulkhead_from_section,
    cut_passage,
    deck_from_waterline,
    deck_panels_from_waterline,
    export_plate_dxf,
    frame_from_section,
    longitudinal_on_shell,
    shell_patch,
    shell_section_template,
)


class CurvedHullFixture:
    def section_at(self, x):
        return (
            cq.Workplane("YZ", origin=(x * 1000, 0, 0))
            .moveTo(-3000, 5600)
            .lineTo(-2400, 1400)
            .threePointArc((0, 0), (2400, 1400))
            .lineTo(3000, 5600)
            .close()
            .val()
        )

    def waterline_at(self, z):
        return cq.Workplane("XY", origin=(0, 0, z * 1000)).ellipse(8000, 3000).val()

    @property
    def shape(self):
        return cq.Solid.extrudeLinear(self.section_at(-5), [], (10000, 0, 0)).Shells()[
            0
        ]


class StructureTests(unittest.TestCase):
    def test_native_ring_floor_passages_and_manufacturing_dxf(self):
        hull = CurvedHullFixture()
        holes = [
            {"center_m": [0, y, 2.4], "hole_diameter_m": 0.18} for y in (-1.2, 1.0)
        ]
        light = [{"center_m": [0, 0.4, 1.7], "hole_diameter_m": 0.44}]
        frame = frame_from_section(
            hull.section_at(0),
            0.28,
            0.018,
            penetrations=holes,
            lightening=light,
            block_x=(-1, 1),
        )
        self.assertTrue(frame.isValid())
        self.assertFalse(frame.isInside(cq.Vector(0, 0, 3800)))
        for y in (-1200, 1000):
            self.assertFalse(frame.isInside(cq.Vector(0, y + 88, 2400)))
            self.assertTrue(frame.isInside(cq.Vector(0, y + 94, 2400)))
        self.assertFalse(frame.isInside(cq.Vector(0, 400, 1700)))
        self.assertTrue(frame.isInside(cq.Vector(0, 622, 1700)))
        self.assertGreater(frame.BoundingBox().xlen, 18.0)
        with TemporaryDirectory() as directory:
            path = export_plate_dxf(frame, Path(directory) / "frame.dxf")
            drawing = ezdxf.readfile(path)
            self.assertEqual(drawing.units, 4)
            self.assertEqual(
                sorted(
                    round(e.dxf.radius) for e in drawing.modelspace().query("CIRCLE")
                ),
                [90, 90, 220],
            )
            template = shell_section_template(hull, 0.0, Path(directory) / "mould.dxf")
            self.assertTrue(ezdxf.readfile(template).modelspace().query("ARC"))
        with self.assertRaisesRegex(ValueError, "rim"):
            frame_from_section(
                hull.section_at(0),
                0.28,
                0.018,
                penetrations=[{"center_m": [0, 6.0, 2.4], "hole_diameter_m": 0.18}],
            )

    def test_local_deck_clipped_structure_and_curved_longitudinals(self):
        hull = CurvedHullFixture()
        block = (-1.0, 1.0)
        water = hull.waterline_at(2.0)
        deck = deck_from_waterline(water, 0.03, block)
        box = deck.BoundingBox()
        for actual, expected in [
            (box.xmin, -1000),
            (box.xmax, 1000),
            (box.zmax, 2000),
            (box.zmin, 1970),
        ]:
            self.assertAlmostEqual(actual, expected, places=3)
        bulk = bulkhead_from_section(hull.section_at(0), 0.018, block_x=block)
        panels = deck_panels_from_waterline(water, 0.03, block, frame_shapes=[bulk])
        self.assertLess(sum(s.Volume() for s in panels), deck.Volume())
        self.assertLess(sum(s.intersect(bulk).Volume() for s in panels), 1)
        bored = cut_passage(bulk, [0, 1, 2.4], [1, 0, 0], 0.2)
        self.assertFalse(bored.isInside(cq.Vector(0, 1000, 2400)))
        self.assertTrue(bored.isInside(cq.Vector(0, 1102, 2400)))
        for side in ("port", "starboard"):
            beam = longitudinal_on_shell(hull, side, 2.0, -0.8, 0.9, 0.16, 0.012, block)
            self.assertTrue(beam.isValid())
            self.assertEqual(beam.Center().y > 0, side == "port")
            self.assertTrue(set(e.geomType() for e in beam.Edges()) - {"LINE"})
        patch = shell_patch(hull, block, side="port", z_range_m=(0.0, 1.0))
        self.assertTrue(patch.Faces())
        self.assertFalse(patch.Solids())
        self.assertTrue(all(f.geomType() != "PLANE" for f in patch.Faces()))


if __name__ == "__main__":
    unittest.main()
