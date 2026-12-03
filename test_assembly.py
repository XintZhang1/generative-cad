import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from assembly_constraints import InterfaceError, propose_mates, selected_pair
from assembly_recommend import accept_mount, recommendations
from cad_sequence import replay
from design_context import desired_motion, model_context
from legacy_sequence_runtime import accept, predict
from evidence import Evidence
from legacy_sequence_runtime import SequenceService

ROOT = Path(__file__).resolve().parent


def fixture():
    return json.loads((ROOT / "examples/bicycle_mount.json").read_text(encoding="utf8"))


class AssemblyTests(unittest.TestCase):
    def test_context_precedes_geometry_and_broad_context_keeps_both_motions(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev = Evidence(state_dir=Path(tmp) / "state")
            svc = SequenceService(evidence=ev)
            doc = {
                "dialect": "cadquery-2.8",
                "units": "m",
                "context": "自行车",
                "history": [],
            }
            proposal = predict(doc, Path(tmp) / "out", service=svc)
            self.assertEqual(proposal["stop"], "choose_scope")
            self.assertIn("轮", proposal["recommendations"][0]["op"])
            focused = accept(
                replay(doc).document, proposal["recommendations"][0]["candidate"]
            )
            next_step = predict(focused, Path(tmp) / "out", service=svc)
            self.assertEqual(next_step["stop"], "choose_datum")
            with_plane = accept(
                replay(focused).document, next_step["recommendations"][0]["candidate"]
            )
            self.assertIsInstance(replay(with_plane).result, cq.Workplane)
            accessory = accept(
                replay(doc).document, proposal["recommendations"][2]["candidate"]
            )
            actions = predict(accessory, Path(tmp) / "out", service=svc)
            starter = actions["recommendations"][0]["candidate"]
            self.assertEqual(starter["kind"], "mount_example")
            mount = accept(accessory, starter)
            self.assertEqual(mount["context"], doc["context"])
            self.assertEqual(
                predict(mount, Path(tmp) / "out", service=svc)["stop"], "needs_intent"
            )
            with self.assertRaises(ValueError):
                accept(with_plane, starter)
        doc = fixture()
        doc["context"] = "自行车"
        motion, _, rows, _, _ = recommendations(replay(doc))
        self.assertEqual(motion, "unspecified")
        self.assertEqual(
            {r["op"] for r in rows if r["status"] == "needs_intent"},
            {"round_bores", "parallel_slots"},
        )
        for row in (r for r in rows if r["candidate"]):
            selected = accept_mount(doc, row["candidate"])
            motion, source, choices, _, _ = recommendations(replay(selected))
            self.assertEqual(
                (source, choices[0]["status"]), ("selected_candidate", "verified")
            )
            self.assertEqual(motion, "slide" if row["profile"] == "slots" else "fixed")
            selected["context"] = "设计另一辆自行车"
            self.assertEqual(recommendations(replay(selected))[0], "unspecified")

    def test_generated_mates_respond_to_task_and_survive_parameter_edit(self):
        doc = fixture()
        for task, operation, degree in (
            ("固定定位", "round_bores", 0),
            ("需要连续调位", "parallel_slots", 1),
        ):
            doc["context"] = "自行车水壶架" + task
            _, _, rows, _, _ = recommendations(replay(doc))
            self.assertEqual((rows[0]["op"], rows[0]["pose_dof"]), (operation, degree))
            ruled = [r for r in rows if r["status"] == "motion_conflict"]
            self.assertEqual(len(ruled), 1)
            self.assertTrue(ruled[0]["native_verified"])
            self.assertIsNone(ruled[0]["candidate"])
            adopted = accept_mount(doc, rows[0]["candidate"])
            adopted["bindings"] = {**adopted["bindings"], "frame_pitch": 0.070}
            _, _, again, _, _ = recommendations(replay(adopted))
            self.assertEqual(
                (again[0]["status"], again[0]["op"], again[0]["constraints"]),
                ("verified", "existing", adopted["assembly_constraints"]),
            )
        self.assertEqual(desired_motion("不需要连续调位")[0], "fixed")
        self.assertEqual(desired_motion("不需要沿下管调节")[0], "fixed")
        self.assertEqual(
            desired_motion(
                "The carriage must not slide. However, unless the pin is engaged, leave it free."
            )[0],
            "unspecified",
        )
        self.assertEqual(
            desired_motion("The carriage must not slide along the rail inboard")[0],
            "unspecified",
        )
        self.assertEqual(
            desired_motion(
                "The carriage must not slide. After assembly, inspect the pin."
            )[0],
            "fixed",
        )
        self.assertEqual(
            desired_motion(
                "The carriage must not slide. However, except for the locating pin, inspect every fastener."
            )[0],
            "fixed",
        )
        for reference in ("the lower flange", "the cam follower", "the forward rail"):
            self.assertEqual(
                desired_motion(f"The carriage must not slide along {reference}")[0],
                "fixed",
            )
        for qualifier in ("sideways", "unlocked", "rearward"):
            self.assertEqual(
                desired_motion(
                    f"The carriage must not slide along the lower flange {qualifier}"
                )[0],
                "unspecified",
            )
        self.assertEqual(
            desired_motion("The carriage must not slide along the rail backward")[0],
            "unspecified",
        )
        for punctuation in (",", "，", ";", "。"):
            self.assertEqual(
                desired_motion(
                    f"The carriage must not slide{punctuation} unless the pin is released"
                )[0],
                "unspecified",
            )
        self.assertEqual(
            desired_motion(
                "The carriage must not slide along the amber fixture",
                datum_names=["amber fixture"],
            )[0],
            "fixed",
        )
        for datum in (
            "the guide rail",
            "the assembly rail",
            "the left dovetail",
            "$axis_B",
        ):
            self.assertEqual(
                desired_motion(f"The carriage must not slide along {datum}")[0], "fixed"
            )
        for bound in (
            ".5 mm or more",
            "0.5 mm",
            "along the guide rail .5 mm",
            "along the left dovetail freely",
        ):
            self.assertEqual(
                desired_motion(f"The carriage must not slide {bound}")[0], "unspecified"
            )
        for suffix in (
            "freely",
            "continuously during fitting",
            "beyond the stop",
            "without releasing the pin",
        ):
            self.assertEqual(
                desired_motion(f"The bracket must not even slide {suffix}")[0],
                "unspecified",
            )
        for qualifier in (
            "continuously",
            "freely",
            "accidentally",
            "axially",
            "slightly",
        ):
            self.assertEqual(
                desired_motion(f"The bracket must not {qualifier} slide")[0],
                "unspecified",
            )
        for phrase in (
            "must not ever slide or translate",
            "must not even slightly slide",
            "must not even slide",
            "must not even slide along the down tube during trial fitting",
        ):
            self.assertEqual(desired_motion("The bracket " + phrase)[0], "fixed")
        self.assertEqual(
            desired_motion("The bracket must not only slide")[0], "unspecified"
        )
        self.assertEqual(
            desired_motion("The bracket must not be prevented from sliding")[0],
            "unspecified",
        )
        self.assertEqual(
            desired_motion("There is no need to slide during fitting")[0], "fixed"
        )
        self.assertEqual(
            desired_motion("The bracket must not rotate and must slide during fitting")[
                0
            ],
            "slide",
        )
        self.assertEqual(
            desired_motion("The bracket must not move or slide during fitting")[0],
            "fixed",
        )
        self.assertEqual(desired_motion("尚未决定是否沿下管滑动")[0], "unspecified")

    def test_slots_have_finite_travel_and_lock_keeps_operator_symbol(self):
        doc = fixture()
        doc["bindings"]["chosen"] = 0.004
        doc["mount"]["lock_offset"] = "$chosen"
        _, _, rows, _, _ = recommendations(replay(doc))
        self.assertEqual(rows[0]["pose_dof"], 0)
        self.assertEqual(rows[0]["constraints"][-1]["value"], "$chosen")
        self.assertAlmostEqual(rows[0]["verified_offsets_m"][0], 0.004)
        doc["bindings"]["chosen"] = 0.15
        self.assertFalse(any(r["candidate"] for r in recommendations(replay(doc))[2]))

    def test_short_or_unbound_slot_is_excluded_before_operator_chooses(self):
        doc = fixture()
        doc["context"] = "设计一辆自行车"
        doc["quantities"]["minimum"] = "length"
        doc["mount"]["required_travel"] = "$minimum"
        for requirement, status in [
            (0.1, "motion_conflict"),
            (None, "needs_binding"),
            (-0.01, "invalid_requirement"),
        ]:
            doc["bindings"]["minimum"] = requirement
            _, _, rows, _, _ = recommendations(replay(doc))
            by_op = {r["op"]: r for r in rows}
            self.assertIsNone(by_op["parallel_slots"]["candidate"])
            self.assertEqual(by_op["parallel_slots"]["status"], status)
            self.assertIsNotNone(by_op["round_bores"]["candidate"])
        doc["context"] = "沿下管连续调位"
        doc["bindings"]["pin_diameter"] = 0.05
        doc["bindings"]["minimum"] = -0.01
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            recommendations(replay(doc))

    def test_reference_binding_errors_and_hidden_material(self):
        parent = (
            cq.Workplane()
            .rect(100, 25)
            .extrude(3)
            .faces(">Z")
            .workplane()
            .pushPoints([(-30, 0), (30, 0)])
            .hole(6)
            .val()
        )
        blind = (
            cq.Workplane()
            .rect(100, 25)
            .extrude(5)
            .faces("<Z")
            .workplane()
            .pushPoints([(-30, 0), (30, 0)])
            .hole(6, 2)
            .val()
        )
        base = selected_pair(parent, ">Z", [1, 0, 0])
        part = selected_pair(blind, "<Z", [1, 0, 0], True)
        with self.assertRaisesRegex(InterfaceError, "obstructs"):
            propose_mates(parent, base, blind, part, 5)
        with self.assertRaises(InterfaceError):
            selected_pair(parent, ">Z", [0, 1, 0])

    def test_swept_pins_find_a_bridge_between_sampled_positions(self):
        holes = [(-30, 0), (30, 0)]
        fixed = (
            cq.Workplane()
            .rect(100, 25)
            .extrude(3)
            .faces(">Z")
            .workplane()
            .pushPoints(holes)
            .hole(6)
            .val()
        )
        plate = (
            cq.Workplane()
            .rect(100, 25)
            .extrude(5)
            .faces(">Z")
            .workplane()
            .pushPoints(holes)
            .slot2D(20, 6)
            .cutThruAll()
        )
        bridge = cq.Workplane().box(0.3, 8, 0.5).translate((-27.5, 0, 3))
        blocked = plate.union(bridge).val()
        base = selected_pair(fixed, ">Z", [1, 0, 0])
        with self.assertRaisesRegex(InterfaceError, "within the slot travel"):
            propose_mates(
                fixed, base, blocked, selected_pair(blocked, "<Z", [1, 0, 0], True), 0.8
            )

    def test_blind_floor_is_independent_of_distant_geometry(self):
        points = [(-30, 0), (30, 0)]
        rail = (
            cq.Workplane()
            .rect(12000, 15)
            .extrude(3)
            .faces(">Z")
            .workplane()
            .pushPoints(points)
            .hole(6)
            .val()
        )
        plate = (
            cq.Workplane()
            .rect(100, 25)
            .extrude(5)
            .faces("<Z")
            .workplane()
            .pushPoints(points)
            .hole(6, 4.996)
            .val()
        )
        with self.assertRaisesRegex(InterfaceError, "obstructs"):
            propose_mates(
                rail,
                selected_pair(rail, ">Z", [1, 0, 0]),
                plate,
                selected_pair(plate, "<Z", [1, 0, 0], True),
                5,
            )

    def test_scene_maps_tilted_seat_to_world_station(self):
        import numpy as np
        from assembly_view import placed_scene

        center = [40, 70, 10]
        axes = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        seat = {"axes": axes, "center_m": (np.array(center) / 1000).tolist()}
        frame = cq.Workplane().box(2, 4, 6).val().translate(tuple(center))
        moving = frame.translate((10, 0, 0))
        scene = {
            "units": "m",
            "nodes": {"a": [0, 0, 0], "b": [1, 0, 0]},
            "support_tube": ["a", "b"],
            "station": 0.25,
            "seat_offset_m": 0.03,
            "outward_hint": [0, 0, 1],
            "tubes": [],
        }
        _, support, part, camera_basis = placed_scene(frame, moving, seat, scene)
        np.testing.assert_allclose(support.Center().toTuple(), [250, 0, 30], atol=1e-8)
        np.testing.assert_allclose(part.Center().toTuple(), [250, 0, 40], atol=1e-8)
        np.testing.assert_allclose(camera_basis, np.eye(3))
        scene["nodes"]["b"][0] = 501
        with self.assertRaises(ValueError):
            placed_scene(frame, moving, seat, scene)

    def test_nested_deepcad_rings_and_disconnected_profiles(self):
        from math import pi
        from assembly_benchmark import deepcad_face, directed_prism
        from history import DesignError

        def point(x, y, z):
            return dict(x=x, y=y, z=z)

        def loop(x, radius):
            return {
                "is_outer": True,
                "profile_curves": [
                    {
                        "type": "Circle3D",
                        "radius": radius,
                        "center_point": point(x, 0, 0),
                    }
                ],
            }

        sk = {
            "transform": {
                "origin": point(0, 0, 0),
                "x_axis": point(1, 0, 0),
                "y_axis": point(0, 1, 0),
                "z_axis": point(0, 0, 1),
            }
        }
        shape, normal = deepcad_face(sk, {"loops": [loop(0, 1), loop(0, 3)]})
        self.assertAlmostEqual(cq.Shape.cast(shape).Area(), (30**2 - 10**2) * pi)
        reverse = cq.Shape.cast(
            directed_prism(shape, normal, "REVERSE", 6)
        ).BoundingBox()
        self.assertAlmostEqual(reverse.zmax, 0)
        self.assertAlmostEqual(reverse.zmin, -6)
        with self.assertRaises(DesignError):
            deepcad_face(sk, {"loops": [loop(5, 1), loop(0, 1)]})

    def test_model_cannot_override_verified_mobility(self):
        class Reviewer:
            def generate(self, mode, instruction, payload):
                self.seen = payload
                return {
                    "motion": "fixed",
                    "quote": "自行车",
                    "ratings": {
                        k: {
                            "priority": "preferred" if k == "round_bores" else "low",
                            "reason": "test preference",
                        }
                        for k in payload["candidates"]
                    },
                }

        provider = Reviewer()
        doc = fixture()
        doc["context"] = "自行车试装时需要连续调位。目标尺寸 123.45 mm。"
        _, _, rows, _, _ = recommendations(replay(doc), "teacher", provider)
        self.assertEqual(rows[0]["op"], "parallel_slots")
        self.assertNotIn("123.45", str(provider.seen))
        self.assertNotIn("bindings", provider.seen)
        self.assertIn(
            "sum",
            str(provider.seen["candidates"]["parallel_slots"]["symbol_relations"]),
        )
        self.assertEqual(
            model_context("$width2=1.8e-3 m，孔距 64 mm"),
            "$width2=<Q0> m，孔距 <Q1> mm",
        )
        doc["context"] = "自行车"
        motion, _, rows, _, _ = recommendations(replay(doc), "teacher", provider)
        self.assertEqual(motion, "unspecified")
        self.assertEqual(rows[0]["status"], "needs_intent")

        class ReversedReviewer:
            def generate(self, mode, instruction, payload):
                return {
                    **provider.generate(mode, instruction, payload),
                    "motion": "slide",
                    "quote": "stationary",
                }

        doc["context"] = "Keep the bracket stationary during trial fitting."
        motion, _, rows, _, _ = recommendations(
            replay(doc), "teacher", ReversedReviewer()
        )
        self.assertEqual((motion, rows[0]["op"]), ("fixed", "round_bores"))
        doc["context"] = "Decide whether the bracket should be stationary."
        motion, _, rows, _, _ = recommendations(
            replay(doc), "teacher", ReversedReviewer()
        )
        self.assertEqual(motion, "unspecified")
        self.assertEqual(rows[0]["status"], "needs_intent")
