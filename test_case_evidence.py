from hashlib import sha256
import json
from pathlib import Path
import unittest

from case_replay import verify_case
from environment_codec import digest


ROOT = Path(__file__).resolve().parent


class PublishedEvidenceTests(unittest.TestCase):
    def test_directed_material_checks_share_geometry_without_modifying_inputs(self):
        import cadquery as cq
        from source_stock import solid_difference
        from quality_oracle import native_bytes
        target = cq.Solid.makeBox(10, 10, 10)
        actual = cq.Solid.makeBox(8, 10, 10, cq.Vector(5, 0, 0))
        before = [native_bytes(s.wrapped) for s in (target, actual)]
        check = solid_difference(target, actual.wrapped)
        self.assertEqual(check["status"], "unmet")
        self.assertAlmostEqual(check["excess_mm3"], 300)
        self.assertAlmostEqual(check["missing_mm3"], 500)
        self.assertEqual(before, [native_bytes(s.wrapped) for s in (target, actual)])

    def test_published_native_events_code_and_actual_decision_inputs_match(self):
        records = [
            json.loads(s)
            for s in (ROOT / "examples/verified_cases.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        report = json.loads((ROOT / "quality/live_checks.json").read_bytes())
        self.assertEqual(
            {r["id"] for r in records}, {r["case_id"] for r in report["runs"]}
        )
        for record in records:
            last = None
            calls = []
            work = [row for row in record["events"] if "rounds" in row]
            for step in [*work, record["finish"]]:
                for row in step["rounds"]:
                    if "receipt" not in row:
                        continue
                    receipt = row["receipt"]
                    self.assertEqual(receipt["thinking"], "disabled")
                    self.assertEqual(receipt["model"], "DeepSeek-V4.1-Flash")
                    if receipt["purpose"] == "environment_encoding":
                        memory = json.loads(row["environment_encoding"])
                        self.assertEqual(
                            digest(row["native_events"]), memory["evidence"]
                        )
                        self.assertEqual(memory["parent"], last)
                        self.assertTrue(memory["code"].strip())
                        last = digest([last, memory["evidence"], memory["code"]])
                        self.assertEqual(last, memory["link"])
                    else:
                        self.assertIsNotNone(last)
                        self.assertEqual(row["input_encoding_link"], last)
                    calls.append((receipt["id"], row["request_sha256"]))
            published = next(r for r in report["runs"] if r["case_id"] == record["id"])
            if published["work_order"] not in {"bicycle_pivot_sleeve", "napa_wash_water"}:
                self.assertEqual(record["certification"], published["certificate"])
                self.assertEqual(record["certification"]["work_order"], published["work_order"])
                self.assertTrue(all(record["certification"]["checks"].values()))
            self.assertEqual(
                calls, [(r["api_id"], r["request_sha256"]) for r in published["calls"]]
            )

    def test_native_source_manifest_is_the_exact_recorded_artifact(self):
        model = json.loads((ROOT / "quality/live_checks.json").read_bytes())
        napa = next(r for r in model["runs"] if r["work_order"] == "napa_wash_water")
        manifest = ROOT / "naval_data/NAPA-OHCM.source.json"
        self.assertEqual(
            sha256(manifest.read_bytes()).hexdigest(),
            napa["source_geometry"][manifest.name],
        )

    def test_known_work_order_cannot_lose_its_certificate_or_change_its_id(self):
        cases = (ROOT / "examples/verified_cases.jsonl").read_text("utf8").splitlines()
        case = next(r for r in map(json.loads, cases) if "certification" in r)
        del case["certification"]
        with self.assertRaisesRegex(ValueError, "certificate"):
            verify_case(case)
        case["id"] = "0"*64
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_case(case)
        from case_store import case_identity

        case["build"]["label"] = "renamed"
        case["id"] = case_identity(case)
        with self.assertRaisesRegex(ValueError, "certificate"):
            verify_case(case)
        with self.assertRaisesRegex(ValueError, "registry"):
            verify_case(case, published=True)

    def test_public_sleeve_replays_without_api_or_hull_download(self):
        for line in (
            (ROOT / "examples/verified_cases.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ):
            record = json.loads(line)
            if "document" in record["source"]:
                self.assertTrue(verify_case(record)["verified"])
                return
        self.fail("Missing portable CAD case.")
