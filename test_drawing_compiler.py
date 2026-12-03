from copy import deepcopy
import json
from pathlib import Path
import unittest

from cad_environment import CadEnvironment
from drawing_compiler import DrawingCompiler, DrawingError
from environment_codec import authored_frame, decision_input, feedback_request, wire_messages
from environment_trace import delta, frame
from cache_usage import summarize
from quality.work_orders import document


class DrawingTests(unittest.TestCase):
    def test_static_types_source_location_and_cache_invalidation(self):
        doc = document("pump_seal_gland")
        compiler = DrawingCompiler()
        plan = compiler.compile(doc)
        self.assertEqual(plan.export()["instructions"][2]["inset"], "$recess")
        doc["bindings"]["seat"] *= 1.1
        self.assertIs(compiler.compile(doc), plan)
        doc["quantities"]["seat"] = "angle_deg"
        with self.assertRaises(DrawingError) as error:
            compiler.compile(doc)
        self.assertEqual(error.exception.diagnostic["code"], "DRAWING_UNIT")
        self.assertEqual(error.exception.diagnostic["path"], "/drawing_contract/checks/0/diameter")
        doc["quantities"]["seat"] = "length"
        for val, code in [(0.02, "DRAWING_SYMBOL"), ("$unknown", "DRAWING_UNKNOWN_SYMBOL")]:
            bad = deepcopy(doc)
            bad["drawing_contract"]["checks"][0]["diameter"] = val
            with self.assertRaises(DrawingError) as error:
                compiler.compile(bad)
            self.assertEqual(error.exception.diagnostic["code"], code)

    def test_valid_solid_with_wrong_shoulder_fails_at_specified_station(self):
        env = CadEnvironment(document("pump_seal_gland"))
        wrong = env.apply(env.initial, {"kind": "cad", "step": ["pilot", "plane", "hole", ["$shaft"]]})
        self.assertTrue(wrong.kernel["valid"])
        with self.assertRaises(DrawingError) as error:
            env.finish(wrong)
        self.assertEqual({r["id"]: r["code"] for r in error.exception.diagnostic["failed"]},
                         {"entry": "OPENING_DIAMETER", "shoulder": "NO_STATION_FACE", "profile": "AXIAL_PROFILE_MISMATCH"})
        correct = {"kind": "cad", "step": ["seat", "plane", "cboreHole", ["$shaft", "$seat", "$recess"]]}
        child = env.apply(env.initial, correct)
        self.assertEqual(env.finish(child)["drawing_checks"]["status"], "verified")
        edited = env.edit(child, {"bindings": {"recess": .006}})
        self.assertIs(child.drawing_plan, edited.drawing_plan)
        self.assertEqual(env.finish(edited)["drawing_checks"]["status"], "verified")

    def test_unbound_drawing_dimension_is_observable(self):
        doc = document("cart_access_cover")
        doc["bindings"]["head"] = None
        env = CadEnvironment(doc)
        self.assertEqual(env.initial.drawing_checks["drawing_checks"]["checks"][0]["code"], "DRAWING_NEEDS_BINDING")

    def test_wrong_included_angle_passes_both_rim_gauges_but_fails_profile(self):
        doc = document("cart_access_cover")
        doc["bindings"]["alternate"] = 82
        doc["quantities"]["alternate"] = "angle_deg"
        env = CadEnvironment(doc)
        state = env.apply(env.initial, {"kind": "cad", "step": ["sink", "plane", "cskHole", ["$pilot", "$head", "$alternate"]]})
        self.assertEqual([c["code"] for c in state.drawing_checks["drawing_checks"]["checks"]],
                         ["OK", "OK", "AXIAL_PROFILE_MISMATCH"])
        with self.assertRaises(DrawingError):
            env.finish(state)

    def test_wrong_mobility_blocks_otherwise_working_interface(self):
        recs = Path(__file__).parent / "examples/verified_cases.jsonl"
        for line in recs.read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            if record["source"].get("document", {}).get("mount", {}).get("motion") == "fixed":
                break
        else:
            self.skipTest("The public robot mount has not been collected yet.")
        doc = deepcopy(record["source"]["document"])
        doc["drawing_contract"] = {"schema": "cad-drawing/1", "checks": [
            {"id": "travel", "op": "assembly.mobility", "motion": "slide"}]}
        env = CadEnvironment(doc)
        state = env.initial
        for row in record["events"]:
            if row["kind"] == "accepted":
                state = env.apply(state, row["decision"])
        self.assertEqual(state.assembly["status"], "verified")
        with self.assertRaises(DrawingError) as err:
            env.finish(state)
        self.assertEqual(err.exception.diagnostic["failed"][0]["observed_dof"], 0)

    def test_slot_clearance_and_ref_to_verified_mates(self):
        env = CadEnvironment(document("bicycle_sliding_mount"))
        with self.assertRaises(ValueError):
            env.apply(env.initial, {"kind": "mate", "constraints": "@solved"})
        def trial(width):
            state = env.initial
            for step in [["centres", "layout", "pushPoints", [[["-$part_half", "$zero"], ["$part_half", "$zero"]]]],
                         ["slots", "centres", "slot2D", ["$slot_length", width]], ["open", "slots", "cutThruAll", []]]:
                state = env.apply(state, {"kind": "cad", "step": step})
            solved = env.apply(state, {"kind": "mate", "constraints": "@solved"})
            self.assertEqual(solved.document["assembly_constraints"], state.assembly["constraints"])
            return solved

        narrow = trial("$pin_diameter")
        self.assertEqual(narrow.assembly["pose_dof"], 1)
        with self.assertRaises(DrawingError) as err:
            env.finish(narrow)
        self.assertEqual(err.exception.diagnostic["failed"][0]["code"], "MOUNT_OPENING_WIDTH")
        self.assertEqual(env.finish(trial("$diameter"))["drawing_checks"]["status"], "verified")


class WireTests(unittest.TestCase):
    def test_wire_keeps_exact_author_bytes_and_native_data_but_omits_host_hashes(self):
        original = [{"role": "system", "content": "CAD"}, frame("snapshot", 1, state={"link": "physical_reference"})]
        enc, prev, evidence, _ = feedback_request(original, 1)
        code = ' råw\n{"link":"model content"} '
        memory = authored_frame(1, prev, evidence, code)
        dec = wire_messages(decision_input(enc, memory))
        self.assertEqual(dec[:-2], wire_messages(enc))
        self.assertEqual(dec[:2], original)
        self.assertEqual(dec[-2], {"role": "assistant", "content": code})
        self.assertNotIn("link", json.loads(dec[-1]["content"]))
        self.assertEqual(json.loads(wire_messages([frame("encoding_checkpoint", 2, link="x", code=code)])[0]["content"])["code"], code)

    def test_sparse_environment_map_is_lossless(self):
        common = {str(i): str(i)*12 for i in range(35)}
        before = {"symbols": {**common, "remove": "val", "change": "old"}}
        after = {"symbols": {**common, "add": "val", "change": None}}
        op = delta(before, after)["map_patch"]["symbols"]
        decoded = {k: v for k, v in before["symbols"].items() if k not in op["remove"]}
        decoded.update(op["update"])
        self.assertEqual(decoded, after["symbols"])

    def test_cache_rate_is_token_weighted_and_incomplete_rows_are_counted(self):
        rows = [{"receipt": {"prompt_cache_hit_tokens": h, "prompt_cache_miss_tokens": m,
                             "prompt_tokens": h+m, "completion_tokens": 1}}
                for h, m in [(90, 10), (0, 10)]]
        s = summarize([*rows, {"receipt": None}, {"receipt": {"prompt_tokens": 4}, "error": "transport"}])
        self.assertEqual((s["calls"], s["metered_calls"], s["errors"], s["pending_receipts"]), (4, 2, 1, 1))
        self.assertEqual(s["input_hit_fraction"], 90/110)
