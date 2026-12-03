from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq
import numpy as np

from assembly_constraints import opening
from cad_sequence import replay
from evidence import Evidence, ROOT
from relation_runtime import (
    RelationResolver,
    accept_relation,
    pending_request,
    request_slots,
    seat,
    sources_for,
)
from legacy_sequence_runtime import SequenceService, accept, predict
from symbol_pointer import inputs, prefix_tokens, words
from symbolic import NeedValues


def fixture():
    return json.loads(
        (ROOT / "examples/symbol_relations_m.json").read_text(encoding="utf8")
    )


def draft(doc):
    return pending_request(doc, ["slot_length", "slot_width"])


def measured_slot(shape):
    face = seat(cq.Shape.cast(shape))
    port = opening(face.innerWires()[0])
    return np.array([2 * port.radius, 2 * port.radius + np.linalg.norm(port.spine)])


class SymbolRelationTests(unittest.TestCase):
    def test_same_dimensions_follow_different_editable_datums(self):
        original = fixture()
        prepared = draft(original)
        current = replay(prepared)
        resolver = RelationResolver(current, ROOT / "models")
        for role, source, change, expected in [
            ("下管座", "tube_radius", 0.001, [10, 22]),
            ("检具座", "jig_diameter", 0.001, [9, 29]),
        ]:
            with self.subTest(datum=role):
                doc = {
                    **prepared,
                    "context": original["context"].replace("下管座", role),
                }
                branch, audit = resolver.resolve(doc)
                self.assertTrue(audit["used_raw_choice"])
                self.assertEqual(branch["relations"]["slot_width"]["args"], [source])
                part = accept_relation(doc, branch)
                np.testing.assert_allclose(
                    measured_slot(replay(part).shape),
                    [8, 20 if role == "下管座" else 28],
                    atol=1e-6,
                )
                changed = deepcopy(part)
                changed["bindings"][source] += change
                np.testing.assert_allclose(
                    measured_slot(replay(changed).shape), expected, atol=1e-6
                )
                changed["bindings"][
                    "jig_diameter" if role == "下管座" else "tube_radius"
                ] += 0.0005
                np.testing.assert_allclose(
                    measured_slot(replay(changed).shape), expected, atol=1e-6
                )

    def test_identical_symbolic_histories_switch_the_native_reference(self):
        doc = draft(fixture())
        prefix = prefix_tokens(doc)
        original = RelationResolver(replay(doc), ROOT / "models")
        self.assertEqual(
            original.resolve(doc)[0]["relations"]["slot_width"]["kind"], "double"
        )
        doc["bindings"]["long_cut"], doc["bindings"]["shallow_cut"] = (
            doc["bindings"]["shallow_cut"],
            doc["bindings"]["long_cut"],
        )
        self.assertEqual(prefix, prefix_tokens(doc))
        changed = RelationResolver(replay(doc), ROOT / "models")
        choice, audit = changed.resolve(doc)
        self.assertTrue(audit["used_raw_choice"])
        self.assertEqual(
            choice["relations"]["slot_width"],
            {"kind": "equal", "args": ["tube_blind_diameter"]},
        )

    def test_model_inputs_ignore_binding_values_symbol_spelling_and_units(self):
        doc = draft(fixture())

        def encoded(d):
            e = replay(d)
            return inputs(
                prefix_tokens(d),
                d["context"],
                "slot_length",
                sources_for(d),
                e.kernel_tokens,
            )

        reference = encoded(doc)
        self.assertEqual(words("长度 0.005 m"), words("长度 0.09 m"))
        renamed = json.loads(json.dumps(doc).replace("tube_radius", "anonymous_length"))
        self.assertEqual(reference, encoded(renamed))
        metric = deepcopy(doc)
        metric["units"] = "mm"
        metric["bindings"] = {
            n: v * 1000 if v is not None else None for n, v in doc["bindings"].items()
        }
        self.assertEqual(reference, encoded(metric))
        self.assertNotIn("tube_radius", str(reference))
        self.assertNotIn("0.004", str(reference))

    def test_ambiguity_unresolved_sources_and_invalid_slots(self):
        doc = draft(fixture())
        doc["symbol_sources"].append(deepcopy(doc["symbol_sources"][-1]))
        doc["context"] = "自行车"
        resolver = RelationResolver(replay(doc), ROOT / "models")
        for context in ("自行车", "加工这块板时，以下管座的通孔为尺寸基准。"):
            branch, _ = resolver.resolve({**doc, "context": context})
            self.assertEqual(branch["relations"], {})
            self.assertEqual(set(branch["bindings"]), {"slot_width", "slot_length"})
        doc["symbol_sources"][0]["feature"] = "missing"
        unresolved = RelationResolver(replay(doc), ROOT / "models")
        self.assertIsNotNone(unresolved.issue)
        self.assertFalse(unresolved.resolve(doc)[0]["relations"])
        doc["bindings"]["slot_width"] = 0.008
        doc["bindings"]["slot_length"] = 0.020
        with self.assertRaises(ValueError):
            request_slots(doc)
        source = fixture()
        source["quantities"]["slot_length"] = "angle_deg"
        self.assertIsNone(draft(source))

    def test_either_slot_dimension_can_be_fixed_by_the_operator(self):
        for closed, number, missing in (
            ("slot_width", 0.008, "slot_length"),
            ("slot_length", 0.020, "slot_width"),
        ):
            original = fixture()
            original["bindings"][closed] = number
            d = pending_request(original, [missing])
            resolver = RelationResolver(replay(d), ROOT / "models")
            branch, _ = resolver.resolve(d)
            self.assertEqual(list(branch["relations"]), [missing])
            adopted = accept_relation(d, branch)
            self.assertEqual(adopted["bindings"][closed], number)
            np.testing.assert_allclose(
                measured_slot(replay(adopted).shape), [8, 20], atol=1e-6
            )
            d["bindings"][closed] = number + 0.001
            free, _ = resolver.resolve(d)
            self.assertEqual(free["bindings"], {missing: None})

    def test_side_breakout_does_not_certify_an_opposite_face_exit(self):
        from train_symbol_relations import event
        from relation_runtime import observe_source

        d = fixture()
        d["units"] = "mm"
        dims = {"side": 20, "shift": 12, "height": 10, "x": 5, "y": 0, "diam": 2}
        d.update(bindings=dims, quantities=dict.fromkeys(dims, "length"))
        ops = [
            event("a", "Workplane", None, "XY"),
            event("base", "rect", "a", "$side", "$side"),
            event("upper", "workplane", "base", "$height"),
            event("shift", "center", "upper", "$shift", "$y"),
            event("top_rim", "rect", "shift", "$side", "$side"),
            event("taper", "loft", "top_rim"),
            event("top", "faces", "taper", ">Z"),
            {
                "op": "workplane",
                "id": "wp",
                "on": "top",
                "kwargs": {"centerOption": "CenterOfMass"},
            },
            event("offset", "center", "wp", "$x", "$y"),
            event("cut", "hole", "offset", "$diam"),
        ]
        self.assertEqual(
            observe_source(d, {"role": "检具座", "history": ops, "feature": "cut"})[
                "observed"
            ],
            "unverified_exit",
        )
        dims.update(span=60, gap=10, shelf=3, bore_x=17, bridge=4, lift=8, cut_depth=12)
        d["quantities"] = dict.fromkeys(dims, "length")
        shelf = [
            {
                "id": "lower_plane",
                "op": "Workplane",
                "args": ["XY"],
                "kwargs": {"origin": ["$y", "$y", "-$gap"]},
            },
            event("lower_rim", "rect", "lower_plane", "$span", "$side"),
            event("lower", "extrude", "lower_rim", "$shelf"),
            event("upper_face", "faces", "lower", ">Z"),
            event("lower_layout", "workplane", "upper_face"),
            event("lower_center", "center", "lower_layout", "$bore_x", "$y"),
            event("lower_bore", "hole", "lower_center", "$diam"),
            event("pad", "faces", "lower_bore", ">Z"),
            {
                "id": "bridge_plane",
                "op": "workplane",
                "on": "pad",
                "kwargs": {"centerOption": "CenterOfBoundBox"},
            },
            event("bridge_center", "center", "bridge_plane", "-$x", "$y"),
            event("bridge_rim", "rect", "bridge_center", "$bridge", "$side"),
            event("connected", "extrude", "bridge_rim", "$lift"),
            event("single_body", "union", "taper", "@connected"),
        ]
        extended = [
            *ops[:6],
            *shelf,
            {**ops[6], "on": "single_body"},
            *ops[7:-1],
            event("cut", "hole", "offset", "$diam", "$cut_depth"),
        ]
        self.assertEqual(
            observe_source(
                d, {"role": "检具座", "history": extended, "feature": "cut"}
            )["observed"],
            "unverified_exit",
        )

    def test_independent_phrasings_and_linear_candidate_count(self):
        from train_symbol_relations import LANGUAGE_FREE
        from symbol_pointer import expressions

        d = draft(fixture())
        r = RelationResolver(replay(d), ROOT / "models")
        for phrase in LANGUAGE_FREE:
            for role in ("下管座", "检具座"):
                b, _ = r.resolve({**d, "context": phrase.format(role)})
                self.assertFalse(b["relations"])
        sources = [
            {"measure": m, "role": str(i)}
            for i in range(1000)
            for m in ("travel", "radius")
        ]
        self.assertEqual(len(expressions(sources, "slot_length")), 2001)
        self.assertEqual(len(expressions(sources, "diameter")), 3001)

    def test_small_lateral_vent_with_intact_end_rims_is_not_a_closed_bore_wall(self):
        from train_symbol_relations import event
        from relation_runtime import observe_source

        d = fixture()
        dims = {"span": 20, "length": 1000, "vent": 0.06, "dia": 6}
        d.update(units="mm", bindings=dims, quantities=dict.fromkeys(dims, "length"))
        ops = [
            event("xy", "Workplane", None, "XY"),
            event("outline", "rect", "xy", "$span", "$span"),
            event("stock", "extrude", "outline", "$length"),
            event("side", "faces", "stock", ">X"),
            {
                "id": "cross",
                "op": "workplane",
                "on": "side",
                "kwargs": {"centerOption": "CenterOfMass"},
            },
            event("vent_hole", "hole", "cross", "$vent"),
            event("top", "faces", "vent_hole", ">Z"),
            {
                "id": "axial",
                "op": "workplane",
                "on": "top",
                "kwargs": {"centerOption": "CenterOfMass"},
            },
            event("cut", "hole", "axial", "$dia"),
        ]
        self.assertEqual(
            observe_source(d, {"role": "检具座", "history": ops, "feature": "cut"})[
                "observed"
            ],
            "unverified_exit",
        )

    def test_through_bore_can_exit_a_shelf_above_the_lowest_face(self):
        from train_symbol_relations import event
        from relation_runtime import observe_source

        d = fixture()
        d["units"] = "mm"
        dims = {
            "span": 30,
            "height": 8,
            "offset": 10,
            "zero": 0,
            "foot": 4,
            "depth": 5,
            "diam": 6,
        }
        d.update(bindings=dims, quantities=dict.fromkeys(dims, "length"))
        ops = [
            event("xy", "Workplane", None, "XY"),
            event("outline", "rect", "xy", "$span", "$span"),
            event("plate", "extrude", "outline", "$height"),
            event("back", "faces", "plate", "<Z"),
            event("base_plane", "workplane", "back"),
            event("side", "center", "base_plane", "$offset", "$zero"),
            event("foot_outline", "rect", "side", "$foot", "$span"),
            event("step", "extrude", "foot_outline", "$depth"),
            event("seat", "faces", "step", ">Z"),
            {
                "id": "hole_plane",
                "op": "workplane",
                "on": "seat",
                "kwargs": {"centerOption": "CenterOfMass"},
            },
            event("cut", "hole", "hole_plane", "$diam"),
        ]
        self.assertEqual(
            observe_source(d, {"role": "下管座", "history": ops, "feature": "cut"})[
                "observed"
            ],
            "through",
        )

    def test_ordinary_decoder_candidate_uses_the_same_trained_pointer(self):
        class HoleChoice:
            def options(self, execution):
                return [
                    (
                        "hole",
                        1.0,
                        {
                            "event": {
                                "op": "hole",
                                "id": "new",
                                "on": "layout",
                                "args": ["$fresh"],
                            },
                            "relations": {},
                            "bindings": {"fresh": None},
                        },
                    )
                ]

        current = replay(draft(fixture()))
        current.document.pop("relation_request")
        with tempfile.TemporaryDirectory() as tmp:
            service = SequenceService(
                evidence=Evidence(state_dir=Path(tmp) / "state"), policy=HoleChoice()
            )
            row = service.recommend(current, limit=1)[0]
            self.assertTrue(row["symbol_prediction"]["used_raw_choice"])
            self.assertEqual(row["status"], "executed")
            branch = row["candidate"]
            self.assertEqual(
                branch["relations"]["fresh"],
                {"kind": "double", "args": ["tube_radius"]},
            )
            self.assertEqual(
                accept(current.document, branch)["quantities"]["fresh"], "length"
            )

    def test_studio_entry_replays_and_reopens_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = SequenceService(evidence=Evidence(state_dir=Path(tmp) / "state"))
            original = fixture()
            result = predict(original, Path(tmp) / "run", service=service)
            self.assertEqual(result["stop"], "executed")
            root = Path(result["directory"])
            self.assertTrue((root / "predicted.gcad").exists())
            self.assertTrue((root / "predicted.png").exists())
            imported = cq.importers.importStep(str(root / "predicted.step")).val()
            np.testing.assert_allclose(
                measured_slot(imported.wrapped), [8, 20], atol=1e-6
            )
            simplified = json.loads(
                (root / "simplified.json").read_text(encoding="utf8")
            )
            adopted = accept(simplified, result["recommendations"][0]["candidate"])
            self.assertEqual(adopted["history"], original["history"])
            self.assertEqual(adopted["result"], original["result"])
            free = predict(
                {**original, "context": "该尺寸独立设计，待用户赋值。"},
                Path(tmp) / "run",
                service=service,
            )
            self.assertEqual(free["stop"], "needs_binding")
            self.assertFalse((Path(free["directory"]) / "predicted.step").exists())
            with self.assertRaises(NeedValues):
                replay(accept(simplified, free["recommendations"][0]["candidate"]))

    def test_semantic_adviser_must_ground_a_link_in_the_operator_brief(self):
        class RoleDecision:
            def __init__(self, intent, quote):
                self.intent, self.quote = intent, quote

            def generate(self, mode, instruction, payload):
                role = next(
                    k for k, r in payload["reference_roles"].items() if r == "下管座"
                )
                return {
                    "intent": self.intent,
                    "role": role if self.intent == "link" else None,
                    "quote": self.quote,
                }

        doc = draft(fixture())
        text = "下管座旁边装一块板，孔宽由用户独立确定。"
        doc["context"] = text
        current = replay(doc)
        for decision in (
            RoleDecision("independent", "由用户独立确定"),
            RoleDecision("link", "不存在的引用"),
        ):
            resolver = RelationResolver(current, ROOT / "models", "assist", decision)
            b, a = resolver.resolve(doc)
            self.assertFalse(b["relations"])
            self.assertIn(
                a["semantic_interpretation"]["intent"], ("independent", "unknown")
            )
        doc["context"] = "板上的开口要跟着下管座改。"
        resolver = RelationResolver(
            current, ROOT / "models", "teacher", RoleDecision("link", doc["context"])
        )
        b, a = resolver.resolve(doc)
        self.assertEqual(b["relations"]["slot_width"]["args"], ["tube_radius"])
        self.assertEqual(a["semantic_interpretation"]["effort"], "none")


if __name__ == "__main__":
    unittest.main()
