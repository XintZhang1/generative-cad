import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq
import numpy as np

from naval_piping import REFERENCE, VALVE, audit_piping, build_piping, layout


class PipeGalleryTests(unittest.TestCase):
    def test_valve_trim_faces_survive_step_at_full_ship_coordinates(self):
        from naval_build import colored_step, export_piece
        from naval_exchange_audit import read_shape

        original = cq.importers.importStep(str(REFERENCE / VALVE)).val()
        loc = cq.Plane((182117.005, 4500, 5000), (0, 1, 0), (1, 0, 0)).location
        shape = original.moved(loc)
        row = {"id": "test_valve", "kind": "valve", "group": "piping", "shape": shape}
        with TemporaryDirectory() as tmp:
            for filename, export, source in (
                ("valve.step", export_piece, row),
                ("assembly.step", colored_step, [row]),
            ):
                with self.subTest(filename=filename):
                    path = Path(tmp) / filename
                    export(path, source)
                    loaded = read_shape(path)
                    self.assertTrue(loaded.isValid())
                    self.assertEqual(len(loaded.Faces()), len(original.Faces()))
                    self.assertLess((loaded.Center() - shape.Center()).Length, 0.01)

    def test_alternative_doglegs_keep_each_primary_pipe_through_division(self):
        for dn, y, level in (("DN100", 3.2, 5.0), ("DN80", -3.2, 4.65)):
            for turn in (173.1, 178.0):
                with self.subTest(dn=dn, turn=turn):
                    outer = np.sign(y) * 4.5
                    line = layout(
                        [172, 174.4, 176.8, 179.2, 181.6, 184],
                        y,
                        level,
                        4,
                        line_dn=dn,
                        upstream_divisions_m=(180.4,),
                        route_points=[
                            (170.5, y, level),
                            (turn, y, level),
                            (turn, outer, level),
                            (185.6, outer, level),
                        ],
                    )
                    crossing = [
                        r
                        for r in line["items"]
                        if r["kind"] == "straight" and r["a_m"][0] < 180.4 < r["b_m"][0]
                    ]
                    self.assertEqual([r["dn"] for r in crossing], [dn])
                    self.assertEqual(
                        sum(r["kind"] == "reducer" for r in line["items"]),
                        int(dn == "DN100"),
                    )
                    self.assertEqual(
                        sum(
                            r["kind"] == "valve" and r["dn"] == "DN80"
                            for r in line["items"]
                        ),
                        1,
                    )

    def test_folded_route_is_not_accepted_as_a_return_bend(self):
        with self.assertRaisesRegex(ValueError, "return bend"):
            layout(
                [0, 2, 4],
                3,
                2.2,
                1.6,
                route_points=[(-1, 3, 2.2), (2, 3, 2.2), (1, 3, 2.2)],
            )

    @unittest.skipUnless(
        (REFERENCE / VALVE).is_file(),
        "Run naval_piping.fetch_reference() to obtain the verified public STEP",
    )
    def test_measured_gallery_and_offset_frame(self):
        plan = layout([0, 2, 4, 6], 3, 2.2, 1.6)
        shapes = build_piping(plan)
        frames = {}
        for p in plan["penetrations"]:
            x, y, z = np.asarray(p["center_m"]) * 1000
            plate = cq.Solid.makeBox(12, 400, 400, (x - 6, y - 200, z - 200))
            bore = cq.Solid.makeCylinder(
                p["hole_diameter_m"] * 500, 12, (x - 6, y, z), (1, 0, 0)
            )
            frames[p["id"]] = plate.cut(bore)
        good = audit_piping(plan, shapes, frame_shapes=frames)
        self.assertTrue(
            good["passed"], {k: v for k, v in good["checks"].items() if not v["passed"]}
        )
        bad_id = plan["penetrations"][0]["id"]
        frames[bad_id] = frames[bad_id].translate((0, 80, 0))
        valve = next(i["id"] for i in plan["items"] if i["kind"] == "valve")
        shapes[valve] = shapes[valve].translate((6, 0, 0))
        bad = audit_piping(plan, shapes, frame_shapes=frames)
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["checks"][bad_id + ".frame_opening"]["passed"])
        self.assertTrue(
            any(
                not v["passed"]
                for k, v in bad["checks"].items()
                if valve in k and "~" in k
            )
        )


if __name__ == "__main__":
    unittest.main()
