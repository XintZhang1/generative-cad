from copy import deepcopy
import unittest

from scene_brief import prepare_brief


class SceneBriefTests(unittest.TestCase):
    def test_natural_language_dimensions_get_named_editable_metre_bindings(self):
        text = "底板长240 mm、宽8cm、高0.03 m。放置4个孔。"
        source = {"units": "m", "context": text, "history": []}
        document, task = prepare_brief(source)
        self.assertEqual(source, {"units": "m", "context": text, "history": []})
        self.assertEqual(document["context"], text)
        self.assertEqual(
            document["bindings"],
            {"length": 0.24, "width": 0.08, "height": 0.03, "count": 4},
        )
        self.assertEqual(
            document["quantities"],
            {
                "length": "length",
                "width": "length",
                "height": "length",
                "count": "count",
            },
        )
        self.assertEqual(task, "底板长$length、宽$width、高$height。放置$count个孔。")

        document["bindings"]["width"] = 0.090
        continued, repeated_task = prepare_brief(document)
        self.assertEqual(continued, document)
        self.assertEqual(repeated_task, task)

    def test_chinese_units_explicit_symbol_names_and_negative_positions(self):
        source = {
            "units": "m",
            "context": "offset_x = −2.5厘米，半径为2毫米，厚3e2微米，整体高度0.1米。",
        }
        result, task = prepare_brief(source)
        self.assertEqual(
            result["bindings"],
            {"offset_x": -0.025, "radius": 0.002, "thickness": 0.0003, "height": 0.1},
        )
        self.assertIn("$offset_x", task)
        self.assertNotIn("2.5", task)

    def test_reuse_matching_roles_and_preserve_conflicts_and_relations(self):
        source = {
            "context": "宽8cm，长240毫米，thickness=3毫米，r=6mm，两处分别为2cm、2cm。",
            "bindings": {"width": 0.08, "length": 0.35, "brief_length": 0.02},
            "quantities": {"width": "length", "r": "scalar"},
            "relations": {"thickness": {"kind": "half", "args": ["width"]}},
        }
        original = deepcopy(source)
        result, task = prepare_brief(source)
        self.assertEqual(source, original)
        self.assertEqual(result["relations"], source["relations"])
        self.assertEqual(result["quantities"]["r"], "scalar")
        self.assertEqual(result["bindings"]["length"], 0.35)
        self.assertEqual(result["bindings"]["length_2"], 0.24)
        self.assertEqual(result["bindings"]["thickness_2"], 0.003)
        self.assertEqual(result["bindings"]["r_2"], 0.006)
        self.assertIn("宽$width", task)
        self.assertIn("$brief_length_2、$brief_length_3", task)
        self.assertNotIn("thickness", result["bindings"])

    def test_unqualified_numbers_and_other_units_are_not_bound_as_lengths(self):
        source = {
            "units": "m",
            "context": "240，8个孔，2ms，3 m²，4 mm/s，速度4米每秒，直径5毫米。",
        }
        result, task = prepare_brief(source)
        self.assertEqual(result["bindings"], {"count": 8, "diameter": 0.005})
        self.assertIn("直径$diameter", task)
        self.assertNotIn("240", task)
        blank, _ = prepare_brief(
            {"context": "生成宽度待定的箱子，图号 9，第2个基准，区间 3 至 6 个孔。"}
        )
        self.assertNotIn("bindings", blank)

    def test_symbol_suffix_and_chinese_prose_have_separate_numeric_boundaries(self):
        source = {
            "units": "mm",
            "context": "$rib2宽8cm另设11个孔；参照$rib2还有12个孔，速度20m/s，面积15mm²。",
        }
        result, task = prepare_brief(source)
        self.assertEqual(
            result["bindings"], {"width": 80.0, "count": 11, "count_2": 12}
        )
        self.assertEqual(
            task,
            "$rib2宽$width另设$count个孔；参照$rib2还有$count_2个孔，速度<Q0>m/s，面积<Q1>mm²。",
        )

    def test_a_changed_brief_keeps_prior_dimensions_used_by_a_prefix(self):
        old, _ = prepare_brief({"context": "宽8cm"})
        old["context"] = "宽9cm"
        new, task = prepare_brief(old)
        self.assertEqual(new["bindings"], {"width": 0.08, "width_2": 0.09})
        self.assertEqual(task, "宽$width_2")

    def test_length_only_provenance_from_older_documents_keeps_edited_values(self):
        from hashlib import sha256

        text = "放置4个孔，宽8cm。"
        stored = {
            "context": text,
            "bindings": {"width": 0.10},
            "quantities": {"width": "length"},
            "brief_dimensions": {
                "context_sha256": sha256(text.encode()).hexdigest(),
                "symbols": ["width"],
            },
        }
        restored, task = prepare_brief(stored)
        self.assertEqual(restored["bindings"], {"width": 0.10, "count": 4})
        self.assertEqual(task, "放置$count个孔，宽$width。")

    def test_an_explicit_repeated_symbol_and_an_edited_relation_stay_shared(self):
        source = {"context": "$span=8cm，另一个零件沿用 $span=80mm。"}
        measured, task = prepare_brief(source)
        self.assertEqual(measured["bindings"], {"span": 0.08, "count": 1})
        del measured["bindings"]["span"]
        measured["bindings"]["half_span"] = 0.06
        measured["relations"] = {"span": {"kind": "double", "args": ["half_span"]}}
        derived, new_task = prepare_brief(measured)
        self.assertEqual(derived, measured)
        self.assertEqual(new_task, task)

    def test_an_explicit_measurement_can_supply_a_missing_prefix_binding(self):
        source = {
            "context": "overall=12毫米",
            "bindings": {"overall": None},
            "quantities": {"overall": "length"},
        }
        prepared, task = prepare_brief(source)
        self.assertEqual(prepared["bindings"], {"overall": 0.012})
        self.assertIsNone(source["bindings"]["overall"])
        self.assertEqual(task, "overall=$overall")

    def test_bulleted_quantities_and_legacy_edited_count_after_range(self):
        from hashlib import sha256

        doc, task = prepare_brief({"context": "- 6 slots\n- 4 holes"})
        self.assertEqual(list(doc["bindings"].values()), [6, 4])
        self.assertEqual(task, "- $count slots\n- $count_2 holes")
        text = "Drill 3 to 6 holes. Drill 4 slots."
        old = {
            "context": text,
            "bindings": {"count": 6, "count_2": 5},
            "quantities": {"count": "count", "count_2": "count"},
            "brief_dimensions": {
                "context_sha256": sha256(text.encode()).hexdigest(),
                "symbols": ["count", "count_2"],
            },
        }
        migrated, task = prepare_brief(old)
        self.assertEqual(migrated["bindings"], old["bindings"])
        self.assertIn("Drill $count_2 slots", task)
        self.assertEqual(prepare_brief(migrated)[1], task)

    def test_count_words_keep_their_feature_context_and_bare_numbers_stay_unbound(self):
        for text, count in (
            ("放置四个孔", 4),
            ("钻二十四孔", 24),
            ("放置两枚销", 2),
            ("Place four holes", 4),
            ("Drill 4 threaded holes", 4),
            ("Use twenty-four copies", 24),
            ("孔的数量为十二", 12),
            ("hole_count=3", 3),
        ):
            with self.subTest(text=text):
                output, task = prepare_brief(
                    {"context": text + "。编号 37，耗时 9 seconds。"}
                )
                self.assertEqual(list(output["quantities"].values()), ["count"])
                self.assertEqual(list(output["bindings"].values()), [count])
                self.assertIn("$" + next(iter(output["bindings"])), task)
                self.assertNotIn("37", task)

    def test_editing_a_text_count_changes_the_real_polar_array_without_regeneration(
        self,
    ):
        import cadquery as cq
        from cad_sequence import DIALECT, replay
        from scene_generation import compile_proposal

        inputs = {
            "dialect": DIALECT,
            "units": "m",
            "history": [],
            "context": "沿圆周布置四个圆柱",
            "bindings": {
                "pitch": 0.025,
                "pin_radius": 0.002,
                "height": 0.01,
                "start": 0,
                "turn": 360,
            },
            "quantities": {
                "pitch": "length",
                "pin_radius": "length",
                "height": "length",
                "start": "angle_deg",
                "turn": "angle_deg",
            },
        }
        source, task = prepare_brief(inputs)
        self.assertEqual(task, "沿圆周布置$count个圆柱")
        program = compile_proposal(
            source,
            {
                "relations": {},
                "free": [],
                "result": "posts",
                "steps": [
                    ["wp", None, "Workplane", ["XY"]],
                    [
                        "locations",
                        "wp",
                        "polarArray",
                        ["$pitch", "$start", "$turn", "$count"],
                    ],
                    ["profiles", "locations", "circle", ["$pin_radius"]],
                    ["posts", "profiles", "extrude", ["$height"], {"combine": False}],
                ],
            },
        )
        for count in (4, 6):
            program["bindings"]["count"] = count
            self.assertEqual(len(cq.Shape.cast(replay(program).shape).Solids()), count)


if __name__ == "__main__":
    unittest.main()
