from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from cad_sequence import DIALECT, replay
from scene_brief import prepare_brief
from scene_generation import compile_proposal, generate_scene


def brief():
    return {
        "dialect": DIALECT,
        "units": "m",
        "context": "自由生成一个可编辑的展示模型。",
        "bindings": {"length": 0.097123, "width": 0.034, "height": 0.012},
        "quantities": dict.fromkeys(("length", "width", "height"), "length"),
        "relations": {},
        "history": [],
    }


def proposal(steps, relations=None):
    return {
        "relations": relations or {},
        "free": [],
        "steps": steps,
        "result": steps[-1][0],
    }


def plate():
    return proposal(
        [
            ["drawing_plane", None, "Workplane", ["XY"]],
            ["profile", "drawing_plane", "rect", ["$length", "$width"]],
            ["body", "profile", "extrude", ["$height"]],
        ]
    )


class RecordedReplies:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, mode, instruction, payload):
        self.calls.append((mode, instruction, deepcopy(payload)))
        return deepcopy(next(self.replies))


class SceneGenerationTests(unittest.TestCase):
    def test_exhausted_native_failure_dispatches_only_from_interactive_workbench(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from cad_studio import interactive_scene, main

        class Journal:
            def __init__(self):
                self.events = []

            def record(self, doc, error):
                self.events.append(error.status)
                return "native-case"

            def wake(self):
                self.events.append("wake")

        bad = plate()
        bad["steps"] += [
            ["rim", "body", "edges", [">Z"]],
            ["bad", "rim", "fillet", ["$length"]],
        ]
        bad["result"] = "bad"
        evidence = Journal()
        with tempfile.TemporaryDirectory() as folder:
            gui = interactive_scene(
                brief(),
                folder,
                "assist",
                evidence,
                provider=RecordedReplies(bad),
                attempts=1,
            )
            self.assertEqual(gui["case_id"], "native-case")
            self.assertEqual(evidence.events, ["operation_failed", "wake"])
            captured = StringIO()
            with redirect_stdout(captured):
                code = main(
                    [
                        "--generate-scene",
                        "--out",
                        folder,
                        "--context",
                        "长 97.123 mm、宽 34 mm、高 12 mm 的底板",
                    ],
                    scene_provider=RecordedReplies(bad, bad, bad),
                )
            report = json.loads(captured.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(
                report["attempts"][-1]["native_status"], "operation_failed"
            )
            self.assertNotIn("case_id", report)

    def test_recorded_scene_proposals_compile_against_their_own_briefs(self):
        from scene_benchmark import scenes

        folder = Path(__file__).resolve().parent / "quality" / "scene_proposals"
        cases = scenes()
        self.assertEqual(
            {p.stem for p in folder.glob("*.json")}, {c["id"] for c in cases}
        )
        for case in cases:
            with self.subTest(case=case["id"]):
                source = {
                    "dialect": DIALECT,
                    "units": "m",
                    "history": [],
                    "context": case["brief"],
                    "bindings": case["dimensions"],
                    "quantities": dict.fromkeys(case["dimensions"], "length"),
                }
                authored = json.loads((folder / (case["id"] + ".json")).read_bytes())
                result = compile_proposal(source, authored)
                self.assertEqual(result["result"], authored["result"])
                self.assertEqual(
                    [step["op"] for step in result["history"]],
                    [step[2] for step in authored["steps"]],
                )

    def test_blank_text_dimensions_reach_native_geometry_without_sending_values(self):
        empty = {
            "dialect": DIALECT,
            "units": "m",
            "history": [],
            "context": "长 97.123 mm、宽 34 mm、高 12 mm 的方块",
        }
        provider = RecordedReplies(plate())
        with tempfile.TemporaryDirectory() as folder:
            result = generate_scene(empty, folder, provider=provider, attempts=1)
        self.assertEqual(result["stop"], "executed")
        self.assertAlmostEqual(
            result["attempts"][0]["volume_m3"], 0.097123 * 0.034 * 0.012
        )
        self.assertIn("$length", provider.calls[0][2]["task"])
        self.assertNotIn("97.123", json.dumps(provider.calls[0][2]))

    def test_selected_face_cannot_be_exported_as_the_finished_solid(self):
        from scene_generation import dump, kernel_job

        result = plate()
        result["steps"].append(["top", "body", "faces", [">Z"]])
        result["result"] = "top"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dump(folder / "document.json", compile_proposal(brief(), result))
            kernel_job(folder)
            self.assertEqual(
                json.loads((folder / "kernel.json").read_bytes())["status"], "invalid"
            )
            self.assertFalse((folder / "predicted.step").exists())

    def test_native_argument_spellings_and_edit_history(self):
        source = compile_proposal(brief(), plate())
        edit = {"op": "edit", "target": "body", "args": ["$width"]}
        source["history"].append(edit)
        addition = proposal(
            [["moved", "body", "translate", [["zero", "-half_w", "height"]]]],
            {"half_w": ["half", "$width"]},
        )
        result = compile_proposal(source, addition)
        self.assertEqual(result["history"][:-1], source["history"])
        self.assertEqual(
            result["history"][-1]["args"], [["$zero", "-$half_w", "$height"]]
        )
        self.assertAlmostEqual(replay(result).result.val().BoundingBox().zlen, 34)
        tagged = compile_proposal(
            source, proposal([["tagged", "body", "tag", ["width"]]])
        )
        self.assertEqual(tagged["history"][-1]["args"], ["width"])
        with self.assertRaisesRegex(ValueError, "Boolean"):
            compile_proposal(
                source,
                proposal(
                    [["moved", "body", "translate", [[False, "$width", "$height"]]]]
                ),
            )

    def test_model_selects_the_entire_history_and_symbol_operands(self):
        doc = brief()
        original = deepcopy(doc)
        other = proposal(
            [
                ["sketch", None, "Workplane", ["XY"]],
                ["rim", "sketch", "circle", ["$half_width"]],
                ["shaft", "rim", "extrude", ["$length"]],
            ],
            {"half_width": ["half", "width"]},
        )
        rectangular = compile_proposal(doc, plate())
        round_body = compile_proposal(doc, other)
        self.assertEqual(
            [e["id"] for e in rectangular["history"]],
            ["drawing_plane", "profile", "body"],
        )
        self.assertEqual(
            [e["op"] for e in round_body["history"]], ["Workplane", "circle", "extrude"]
        )
        self.assertEqual(round_body["history"][1]["args"], ["$half_width"])
        self.assertEqual(
            round_body["relations"]["half_width"], {"kind": "half", "args": ["width"]}
        )
        self.assertEqual(round_body["result"], "shaft")
        self.assertEqual(doc, original)
        self.assertNotAlmostEqual(replay(rectangular).volume, replay(round_body).volume)
        first_volume = replay(round_body).volume
        round_body["bindings"]["width"] /= 2
        self.assertAlmostEqual(replay(round_body).volume / first_volume, 0.25)

    def test_prefix_is_preserved_and_the_result_depends_on_it(self):
        current = compile_proposal(brief(), plate())
        saved = deepcopy(current)
        addition = proposal(
            [
                ["upper", "body", "faces", [">Z"]],
                ["work", "upper", "workplane", []],
                ["bored", "work", "hole", ["$height"]],
            ]
        )
        result = compile_proposal(current, addition)
        self.assertEqual(result["history"][: len(saved["history"])], saved["history"])
        self.assertEqual(current, saved)
        self.assertLess(replay(result).volume, replay(current).volume)
        for invalid in (
            proposal([["body", None, "Workplane", ["XY"]]]),
            proposal(
                [
                    ["another_plane", None, "Workplane", ["YZ"]],
                    [
                        "another_box",
                        "another_plane",
                        "box",
                        ["$height", "$width", "$length"],
                    ],
                ]
            ),
            proposal([["link", "absent", "workplane", []]]),
            proposal([["typo", "body", "union", ["@absent"]]]),
            proposal(
                [
                    [
                        "bad_dimensions",
                        "body",
                        "translate",
                        [["$zero", 0.000123, "$height"]],
                    ]
                ]
            ),
            {**addition, "relations": {"width": ["equal", "height"]}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compile_proposal(saved, invalid)
        self.assertEqual(current, saved)

    def test_quantity_mismatches_are_rejected_at_native_geometry_arguments(self):
        wp = ["wp", None, "Workplane", []]
        sphere = ["sphere", None, "Solid.makeSphere", ["$width"]]
        cases = [
            (
                [["box", None, "Solid.makeBox", ["$length", "$unit", "$height"]]],
                "width",
            ),
            (
                [["cone", None, "Solid.makeCone", ["$width", "$unit", "$height"]]],
                "radius2",
            ),
            ([["ball", None, "Solid.makeSphere", ["$unit"]]], "radius"),
            ([wp, ["ball", "wp", "sphere", ["$unit"]]], "radius"),
            (
                [
                    wp,
                    [
                        "wire",
                        "wp",
                        "polyline",
                        [[["$zero", "$zero"], ["$width", "$unit"]]],
                    ],
                ],
                "listOfXYTuple",
            ),
            (
                [wp, ["moved", "wp", "translate", [["$zero", "-$unit", "$height"]]]],
                "vec",
            ),
            (
                [
                    sphere,
                    [
                        "moved",
                        "sphere",
                        "translate",
                        [],
                        {"vector": ["$zero", "$zero", "$unit"]},
                    ],
                ],
                "vector",
            ),
        ]
        for steps, parameter in cases:
            with (
                self.subTest(steps=steps),
                self.assertRaisesRegex(
                    ValueError, parameter + " expects length, got scalar"
                ),
            ):
                replay(compile_proposal(brief(), proposal(steps)))

        make_box = [
            "box",
            None,
            "Solid.makeBox",
            ["$length", "$width", "$height"],
            {"dir": ["$axis_zero", "$axis_zero", "$unit"]},
        ]
        move = ["moved", "box", "translate", [["$zero", "-$width", "$height"]]]
        result = replay(compile_proposal(brief(), proposal([make_box, move])))
        bbox = result.result.BoundingBox()
        self.assertAlmostEqual(bbox.ymin, -34.0)
        self.assertAlmostEqual(bbox.zmin, 12.0)
        self.assertAlmostEqual(bbox.xlen, 97.123)

    def test_new_object_uses_its_explicit_objects_for_prefix_material(self):
        source = compile_proposal(brief(), plate())
        replaced = proposal(
            [
                ["sphere", None, "Solid.makeSphere", ["$width"]],
                ["other_stack", "body", "newObject", [["@sphere"]]],
                ["finished", "other_stack", "val", []],
            ]
        )
        with self.assertRaisesRegex(ValueError, "active prefix"):
            compile_proposal(source, replaced)
        retained = proposal(
            [
                ["original_solid", "body", "val", []],
                ["frame", None, "Workplane", ["XY"]],
                ["stack", "frame", "newObject", [], {"objlist": ["@original_solid"]}],
            ]
        )
        self.assertAlmostEqual(
            replay(compile_proposal(source, retained)).volume, replay(source).volume
        )

    def test_uncombined_features_and_geometric_references_do_not_supply_prefix_material(
        self,
    ):
        source = compile_proposal(brief(), plate())
        sizes = ["$width", "$width", "$height"]
        for addition in (
            [["solo", "body", "box", sizes, {"combine": False}]],
            [["solo", "body", "box", [*sizes, True, False]]],
            [
                ["face", "body", "faces", [">Z"]],
                ["frame", "face", "workplane", []],
                ["circle", "frame", "circle", ["$height"]],
                ["solid", "circle", "extrude", ["$height", False]],
            ],
            [
                ["original", "body", "val", []],
                ["stock", None, "Solid.makeBox", sizes],
                ["complement", "stock", "cut", ["@original"]],
            ],
            [
                ["face", "body", "faces", [">Z"]],
                ["datum", "face", "val", []],
                ["fresh", None, "Workplane", ["XY"]],
                ["block", "fresh", "box", sizes],
                ["mirrored", "block", "mirror", ["@datum"]],
            ],
        ):
            with (
                self.subTest(addition=addition),
                self.assertRaisesRegex(ValueError, "active prefix"),
            ):
                compile_proposal(source, proposal(addition))

        sketch = compile_proposal(brief(), proposal(plate()["steps"][:2]))
        first_solid = compile_proposal(
            sketch, proposal([["made", "profile", "extrude", ["$height", False]]])
        )
        self.assertGreater(replay(first_solid).volume, 0)

        standalone = [
            ["top", "body", "faces", [">Z"]],
            ["frame", "top", "workplane", []],
            [
                "added",
                "frame",
                "box",
                sizes,
                {"combine": False, "centered": [True, True, False]},
            ],
        ]
        fused = compile_proposal(
            source, proposal(standalone + [["finished", "body", "union", ["@added"]]])
        )
        self.assertGreater(replay(fused).volume, replay(source).volume)
        compound = compile_proposal(
            source,
            proposal(
                standalone
                + [
                    ["a", "body", "val", []],
                    ["b", "added", "val", []],
                    ["finished", None, "Compound.makeCompound", [["@a", "@b"]]],
                ]
            ),
        )
        self.assertEqual(len(replay(compound).result.Solids()), 2)

    def test_native_material_witness_accepts_cuts_and_rejects_a_disjoint_selection(
        self,
    ):
        from scene_generation import dump, kernel_job

        source = compile_proposal(brief(), plate())
        prefix_length = len(source["history"])
        discarded = [
            ["original", "body", "val", []],
            [
                "distant",
                None,
                "Solid.makeBox",
                ["$height", "$height", "$height", ["$length", "$zero", "$zero"]],
            ],
            ["assembly", None, "Compound.makeCompound", [["@original", "@distant"]]],
            ["holder", None, "Workplane", ["@assembly"]],
            ["rightmost", "holder", "solids", [">X"]],
            ["selected", "rightmost", "val", []],
        ]
        drilled = [
            ["top", "body", "faces", [">Z"]],
            ["frame", "top", "workplane", []],
            ["cut", "frame", "hole", ["$height"]],
        ]
        for steps, status in ((discarded, "invalid"), (drilled, "executed")):
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as directory,
            ):
                folder = Path(directory)
                candidate = compile_proposal(source, proposal(steps))
                dump(folder / "document.json", candidate)
                kernel_job(folder, anchor="body", prefix_length=prefix_length)
                check = json.loads((folder / "kernel.json").read_bytes())
                self.assertEqual(check["status"], status, check)
                if status == "invalid":
                    self.assertIn("positive-volume material", check["diagnostic"])
                else:
                    self.assertLess(check["volume_m3"], replay(source).volume / 1000**3)

    def test_explicit_vectors_keep_coordinate_or_direction_units_across_references(
        self,
    ):
        origin = ["point", None, "Vector", [["$length", "$zero", "-$height"]]]
        axis = ["axis", None, "Vector", ["$zero", "$zero", "$unit"]]
        copied = ["copied", None, "Vector", ["@axis"]]
        sizes = ["$length", "$width", "$height"]
        bad = [
            (
                [
                    axis,
                    copied,
                    ["box", None, "Solid.makeBox", sizes, {"pnt": "@copied"}],
                ],
                "pnt expects length, got scalar",
            ),
            (
                [origin, ["box", None, "Solid.makeBox", sizes + ["@point", "@point"]]],
                "dir expects scalar, got length",
            ),
        ]
        for steps, expected in bad:
            with (
                self.subTest(expected=expected),
                self.assertRaisesRegex(ValueError, expected),
            ):
                compile_proposal(brief(), proposal(steps))
        completed = compile_proposal(
            brief(),
            proposal(
                [
                    origin,
                    axis,
                    ["box", None, "Solid.makeBox", sizes + ["@point", "@axis"]],
                ]
            ),
        )
        self.assertEqual(
            completed["history"][1]["args"], ["$axis_zero", "$axis_zero", "$unit"]
        )
        variable = brief()
        variable["bindings"]["variable_offset"] = 0
        variable["quantities"]["variable_offset"] = "length"
        inconsistent_axis = [
            "axis",
            None,
            "Vector",
            ["$variable_offset", "$zero", "$unit"],
        ]
        with self.assertRaisesRegex(ValueError, "dir expects scalar, got length"):
            compile_proposal(
                variable,
                proposal(
                    [
                        inconsistent_axis,
                        ["box", None, "Solid.makeBox", sizes, {"dir": "@axis"}],
                    ]
                ),
            )
        bbox = replay(completed).result.BoundingBox()
        self.assertAlmostEqual(bbox.xmin, 97.123)
        self.assertAlmostEqual(bbox.zmin, -12)
        with self.assertRaisesRegex(ValueError, "expects length, got scalar"):
            compile_proposal(
                completed, proposal([["bad_shift", "box", "translate", ["@axis"]]])
            )
        shifted = compile_proposal(
            completed, proposal([["shift", "box", "translate", ["@point"]]])
        )
        self.assertAlmostEqual(replay(shifted).result.BoundingBox().xmin, 194.246)

    def test_native_failure_can_be_corrected_without_retaining_failed_geometry(self):
        bad = plate()
        bad["steps"] += [
            ["top_edges", "body", "edges", [">Z"]],
            ["giant_fillet", "top_edges", "fillet", ["$length"]],
        ]
        bad["result"] = "giant_fillet"
        provider = RecordedReplies(bad, plate())
        doc = brief()
        with tempfile.TemporaryDirectory() as folder:
            # A working replacement must never create a background kernel-maintenance job.
            result = generate_scene(
                doc, Path(folder), provider=provider, attempts=2, evidence=object()
            )
            self.assertEqual(result["stop"], "executed")
            output = Path(result["directory"])
            stored = json.loads((output / "document.json").read_text(encoding="utf-8"))
            prepared, _ = prepare_brief(doc)
            self.assertEqual(stored, compile_proposal(prepared, plate()))
            self.assertGreater((output / "predicted.step").stat().st_size, 0)
        self.assertEqual([c[0] for c in provider.calls], ["assist", "assist"])
        self.assertNotEqual(provider.calls[0][2], provider.calls[1][2])
        self.assertNotIn(
            str(doc["bindings"]["length"]), json.dumps(provider.calls[0][2])
        )
        self.assertEqual(doc["history"], [])

    def test_unbound_symbol_is_preserved_and_failed_generation_has_no_fallback(self):
        doc = brief()
        doc["bindings"]["height"] = None
        provider = RecordedReplies(plate())
        with tempfile.TemporaryDirectory() as folder:
            result = generate_scene(doc, Path(folder), provider=provider, attempts=1)
            self.assertEqual(result["stop"], "needs_binding")
            self.assertEqual(list(Path(folder).rglob("*.step")), [])
        self.assertIsNone(doc["bindings"]["height"])
        invalid = proposal(
            [["ghost", "missing", "box", ["$width", "$height", "$length"]]]
        )
        provider = RecordedReplies(invalid)
        with tempfile.TemporaryDirectory() as folder:
            result = generate_scene(
                brief(), Path(folder), provider=provider, attempts=1
            )
            self.assertEqual(result["stop"], "failed")
            self.assertEqual(list(Path(folder).rglob("*.step")), [])
        self.assertEqual(len(provider.calls), 1)


if __name__ == "__main__":
    unittest.main()
