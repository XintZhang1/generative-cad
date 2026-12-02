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
            document["bindings"], {"length": 0.24, "width": 0.08, "height": 0.03}
        )
        self.assertEqual(
            document["quantities"], dict.fromkeys(document["bindings"], "length")
        )
        self.assertEqual(task, "底板长$length、宽$width、高$height。放置<Q0>个孔。")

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
        self.assertEqual(result["bindings"], {"diameter": 0.005})
        self.assertIn("直径$diameter", task)
        self.assertNotIn("240", task)
        blank, _ = prepare_brief({"context": "生成一个宽度待定的箱子"})
        self.assertNotIn("bindings", blank)

    def test_symbol_suffix_and_chinese_prose_have_separate_numeric_boundaries(self):
        source = {
            "units": "mm",
            "context": "$rib2宽8cm另设11个孔；参照$rib2还有12个孔，速度20m/s，面积15mm²。",
        }
        result, task = prepare_brief(source)
        self.assertEqual(result["bindings"], {"width": 80.0})
        self.assertEqual(
            task,
            "$rib2宽$width另设<Q0>个孔；参照$rib2还有<Q1>个孔，速度<Q2>m/s，面积<Q3>mm²。",
        )

    def test_a_changed_brief_keeps_prior_dimensions_used_by_a_prefix(self):
        old, _ = prepare_brief({"context": "宽8cm"})
        old["context"] = "宽9cm"
        new, task = prepare_brief(old)
        self.assertEqual(new["bindings"], {"width": 0.08, "width_2": 0.09})
        self.assertEqual(task, "宽$width_2")

    def test_an_explicit_repeated_symbol_and_an_edited_relation_stay_shared(self):
        source = {"context": "$span=8cm，另一个零件沿用 $span=80mm。"}
        measured, task = prepare_brief(source)
        self.assertEqual(measured["bindings"], {"span": 0.08})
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


if __name__ == "__main__":
    unittest.main()
