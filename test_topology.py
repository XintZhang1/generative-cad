import math
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
from OCP.Adaptor3d import Adaptor3d_CurveOnSurface
from OCP.Geom import Geom_Plane
from OCP.Geom2d import Geom2d_Line
from OCP.Geom2dAdaptor import Geom2dAdaptor_Curve
from OCP.GeomAdaptor import GeomAdaptor_Surface
from OCP.gp import gp_Ax2d, gp_Dir, gp_Dir2d, gp_Pln, gp_Pnt, gp_Pnt2d
from cad_sequence import DIALECT, replay
from local_topology import (
    GEOMETRIC_M,
    TOPOLOGICAL_MM,
    bounds_mm,
    load,
    local_tolerance,
    max_distance,
    prepare,
    save,
    topology,
)


class TopologyTests(unittest.TestCase):
    def test_vector_domain_and_stable_sketch_branches(self):
        from quality_oracle import solid_equal

        d = {
            "dialect": DIALECT,
            "units": "m",
            "quantities": {"X": "length", "O": "length"},
            "bindings": {"X": 500, "O": 0},
            "history": [{"id": "p", "op": "Vector", "args": ["$X", "$O", "$O"]}],
        }
        replay(d)
        d["bindings"]["X"] = 500.001
        with self.assertRaisesRegex(ValueError, "domain"):
            replay(d)
        from local_topology import apply_object

        for obj in (cq.Plane((500001, 0, 0)), cq.Location((0, -500001, 0))):
            with self.assertRaisesRegex(ValueError, "domain"):
                apply_object(obj)
        tape = {
            "dialect": DIALECT,
            "history": [
                {"id": "s", "op": "Sketch"},
                {"id": "a", "on": "s", "op": "rect", "args": [10, 10]},
                {"id": "b", "on": "s", "op": "circle", "args": [1]},
            ],
            "result": "a",
        }
        self.assertAlmostEqual(cq.Shape.cast(replay(tape).shape).Area(), 100.0)
        self.assertAlmostEqual(
            cq.Shape.cast(replay({**tape, "result": "b"}).shape).Area(), math.pi
        )

        chain = [("Workplane", []), ("sketch", []), ("rect", [30, 20]), ("vertices", []),
                 ("fillet", [2]), ("finalize", []), ("extrude", [4])]
        history = [dict(id=f"g{i}", op=op, args=args, **({"on": f"g{i-1}"} if i else {}))
                   for i, (op, args) in enumerate(chain)]
        expected = (
            cq.Workplane()
            .sketch()
            .rect(30, 20)
            .vertices()
            .fillet(2)
            .finalize()
            .extrude(4)
            .val()
        )
        result = replay({"dialect": DIALECT, "units": "mm", "history": history})
        self.assertAlmostEqual(result.volume, expected.Volume())
        self.assertEqual(
            len(cq.Shape.cast(result.shape).Faces()), len(expected.Faces())
        )
        branched = {"dialect": DIALECT, "units": "mm", "result": "rounded", "history": [
            {"id":"sketch","op":"Sketch"}, {"id":"face","on":"sketch","op":"rect","args":[30,20]},
            {"id":"corners","on":"face","op":"vertices"}, {"id":"rounded","on":"corners","op":"fillet","args":[2]},
            {"id":"bevel","on":"corners","op":"chamfer","args":[2]}]}
        self.assertAlmostEqual(
            cq.Shape.cast(replay(branched).shape).Area(), expected.Volume() / 4
        )
        chamfer_id = branched["history"][-1]["id"]
        self.assertAlmostEqual(
            cq.Shape.cast(replay({**branched, "result": chamfer_id}).shape).Area(), 592
        )
        wire = cq.Workplane().rect(2, 2).val().wrapped
        self.assertFalse(solid_equal(wire, wire))

    def test_metre_mm_equivalence_and_boundary(self):
        def cylinder(unit, height, radius):
            return replay(
                {
                    "dialect": DIALECT,
                    "units": unit,
                    "bindings": {"H": height, "R": radius, "A": 90},
                    "quantities": {"A": "angle_deg"},
                    "history": [
                        {
                            "id": "s",
                            "op": "Solid.makeCylinder",
                            "args": ["$R", "$H"],
                            "kwargs": {"angleDegrees": "$A"},
                        }
                    ],
                }
            )

        a, b = cylinder("m", 0.2, 0.01), cylinder("mm", 200, 10)
        self.assertAlmostEqual(a.volume, b.volume)
        self.assertAlmostEqual(a.volume, 5000 * math.pi)
        for side in (-1, 1):
            p = cq.Vertex.makeVertex(side * 500000, 0, 0)
            bounds_mm(p.wrapped)
            with self.assertRaisesRegex(ValueError, "domain"):
                bounds_mm(cq.Vertex.makeVertex(side * 500000.001, 0, 0).wrapped)
        with self.assertRaisesRegex(ValueError, "domain"):
            bounds_mm(cq.Solid.makeSphere(2000, cq.Vector(499000, 0, 0)).wrapped)

    def test_locality_and_roundtrip(self):
        base = cq.Workplane().box(40, 30, 20)
        prepare(base.val().wrapped)
        edge = base.edges(">Y and >Z")
        self.assertEqual(len(edge.vals()), 1)
        changed = local_tolerance(edge, 0.04).val().wrapped
        result = topology(changed)
        self.assertEqual(sum(e["tolerance_m"] > 1e-5 for e in result["edges"]), 1)
        self.assertEqual(sum(v["tolerance_m"] > 1e-5 for v in result["vertices"]), 2)
        self.assertTrue(
            all(e["tolerance_m"] == 1e-5 for e in topology(base.val().wrapped)["edges"])
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "part.gcad"
            save(changed, path)
            self.assertEqual(topology(load(path)), result)
        metric = {
            "dialect": DIALECT,
            "units": "m",
            "bindings": {"L": 0.04, "budget": 0.00004},
            "history": [
                {"id": "w", "op": "Workplane"},
                {"id": "b", "op": "box", "on": "w", "args": ["$L", "$L", "$L"]},
                {"id": "e", "op": "edges", "on": "b", "args": [">Y and >Z"]},
                {"id": "t", "op": "localTolerance", "on": "e", "args": ["$budget"]},
            ],
        }
        self.assertEqual(
            max(e["tolerance_m"] for e in topology(replay(metric).shape)["edges"]), 4e-5
        )

    def test_two_fin_gap_and_seam(self):
        line = Geom2dAdaptor_Curve(
            Geom2d_Line(gp_Ax2d(gp_Pnt2d(0, 0), gp_Dir2d(1, 0))), 0, 10
        )

        def fin(z):
            return Adaptor3d_CurveOnSurface(
                line,
                GeomAdaptor_Surface(
                    Geom_Plane(gp_Pln(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)))
                ),
            )

        middle, upper, lower = fin(0), fin(0.006), fin(-0.006)
        self.assertLess(max_distance(middle, upper), TOPOLOGICAL_MM)
        self.assertLess(max_distance(middle, lower), TOPOLOGICAL_MM)
        self.assertGreater(max_distance(upper, lower), TOPOLOGICAL_MM)
        body = prepare(cq.Solid.makeCylinder(7, 20).wrapped)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "seam.gcad"
            save(body, path)
            record = topology(load(path))
            side = next(
                loop["fins"] for loop in record["loops"] if len(loop["fins"]) == 4
            )
            seam = next(
                u["edge"]
                for u in side
                if sum(x["edge"] == u["edge"] for x in side) == 2
            )
            self.assertEqual(len({u["sense"] for u in side if u["edge"] == seam}), 2)
            self.assertEqual(record["geometric_precision_m"], GEOMETRIC_M)
