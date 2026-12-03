from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from deepseek_api import FAMILY, MODEL
from history import DesignError
from maintenance import lease
from naval_build import build, publish_delivery
from naval_program import generate_program, STAGES
from verify_provider_run import read_program_files, verify


class NavalResumeTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)
        self.calls = []

    def transport(self, method, endpoint, **kwargs):
        if endpoint == "/models":
            return {"data": [{"id": MODEL, "name": FAMILY}]}
        self.assertEqual((method, endpoint), ("POST", "/chat/completions"))
        prompt = json.loads(kwargs["json"]["messages"][1]["content"])
        stage = prompt["requested_stage"]
        self.calls.append(stage)
        name = "section_" + stage.lower()
        if "diagnostic" in prompt or "revised" in prompt.get(
            "drawing_acceptance_at_this_stage", ""
        ):
            name += "_revised"
        fragment = {
            "relations": {},
            "stage": {
                "id": stage,
                "ops": [
                    {
                        "id": name,
                        "op": "INTERSECT_STATION",
                        "args": {"shell": "@hull", "x": "$station"},
                    }
                ],
            },
        }
        return {
            "id": f"provider-response-{len(self.calls)}",
            "model": MODEL,
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(fragment)}}
            ],
        }

    def generate(self, **kwargs):
        return generate_program(
            "Cut the hull at the specified station.",
            {"station": 12.0},
            {"sha256": "cad-source", "surface_types": {"BSPLINE": 2}},
            self.out,
            transport=self.transport,
            **kwargs,
        )

    def test_verified_snapshot_keeps_its_original_drawing(self):
        report = self.generate()
        run = Path(report["directory"])
        captured = read_program_files(run)
        changed = json.loads(captured["local_input.json"])
        changed["bindings"]["station"] += 1
        (run / "local_input.json").write_text(json.dumps(changed), encoding="utf8")

        self.assertTrue(verify(run, captured)["raw_replies_reconstruct_program"])
        with self.assertRaisesRegex(ValueError, "Drawing inputs differ"):
            verify(run)

    def test_historical_effort_survives_two_verified_offline_replays(self):
        report = self.generate()
        run = Path(report["directory"])
        saved = json.loads((run / "result.json").read_bytes())
        saved["effort"] = "low"
        for row in saved["attempts"]:
            folder = run / row["directory"]
            request = json.loads((folder / "request.json").read_bytes())
            request.update(thinking={"type":"enabled"}, reasoning_effort="low")
            raw = json.dumps(request).encode()
            (folder / "request.json").write_bytes(raw)
            digest = sha256(raw).hexdigest()
            row["sha256"]["request.json"] = digest
            receipt = json.loads((folder / "receipt.json").read_bytes())
            receipt["request_sha256"] = digest
            raw = json.dumps(receipt).encode()
            (folder / "receipt.json").write_bytes(raw)
            row["sha256"]["receipt.json"] = sha256(raw).hexdigest()
        (run / "result.json").write_text(json.dumps(saved), encoding="utf8")
        self.calls.clear()
        for _ in range(2):
            resumed = self.generate(resume=run)
            self.assertEqual(resumed["effort"], "none")
            self.assertEqual({row["effort"] for row in resumed["attempts"]}, {"low"})
            self.assertEqual(resumed["program"], report["program"])
            run = Path(resumed["directory"])
        self.assertFalse(self.calls)

    def test_publication_lock_name_is_reserved_across_filesystems(self):
        staged = self.out / "candidate"
        staged.mkdir()
        (staged / ".CAD-PUBLISH.LOCK").write_bytes(b"candidate")
        for existing in (False, True):
            destination = self.out / str(existing)
            if existing:
                destination.mkdir()
            with self.assertRaisesRegex(ValueError, "reserved publication lock"):
                publish_delivery(staged, destination)
            self.assertEqual(destination.exists(), existing)
            if existing:
                self.assertEqual(list(destination.iterdir()), [])

    def test_partial_delivery_publication_restores_geometry_and_drawing(self):
        staged = self.out / "candidate"
        staged.mkdir()
        delivery = self.out / "delivery"
        delivery.mkdir()
        old = {
            "block-assembly.step": b"previous geometry",
            "program.json": b"previous program",
            "local_input.json": b"previous drawing",
            "ai-provenance.json": b"previous receipt",
            "supplemental.txt": b"user annotation",
        }
        for name, contents in old.items():
            (delivery / name).write_bytes(contents)
        for name in ("block-assembly.step", "new-component.step", "local_input.json",
                     "program.json", "ai-provenance.json", "result.json"):
            (staged / name).write_bytes(("new " + name).encode())
        expected_candidate = {p.name: p.read_bytes() for p in staged.iterdir()}
        blocked = delivery / "result.json"
        blocked.mkdir()
        (blocked / "existing").write_bytes(b"preserved")
        with self.assertRaises(OSError):
            publish_delivery(staged, delivery)
        self.assertEqual({p.name for p in delivery.iterdir()}, {*old, blocked.name, ".cad-publish.lock"})
        self.assertEqual({name: (delivery / name).read_bytes() for name in old}, old)
        self.assertEqual((blocked / "existing").read_bytes(), b"preserved")
        self.assertEqual({p.name: p.read_bytes() for p in staged.iterdir()}, expected_candidate)

    def test_linked_directory_is_rejected_for_fresh_and_existing_deliveries(self):
        staged = self.out / "candidate"
        staged.mkdir()
        external = self.out / "external"
        external.mkdir()
        (external / "hull.step").write_bytes(b"external hull")
        linked = staged / "linked-parts"
        if os.name == "nt":
            from _winapi import CreateJunction

            CreateJunction(str(external), str(linked))
        else:
            linked.symlink_to(external, target_is_directory=True)
        fresh, existing = self.out / "first-delivery", self.out / "previous-delivery"
        existing.mkdir()
        (existing / "hull.step").write_bytes(b"previous hull")
        for destination in (fresh, existing):
            with self.subTest(destination=destination.name):
                with self.assertRaisesRegex(ValueError, "Linked CAD delivery entry"):
                    publish_delivery(staged, destination)
        self.assertFalse(fresh.exists())
        self.assertEqual({p.name: p.read_bytes() for p in existing.iterdir()}, {"hull.step": b"previous hull"})
        self.assertEqual((external / "hull.step").read_bytes(), b"external hull")

    def test_first_publish_waits_for_creation_lock_and_installs_entire_candidate(self):
        staged = self.out / "candidate"
        (staged / "parts").mkdir(parents=True)
        files = {
            "parts/frame.step": b"finished frame",
            "program.json": b"validated operations",
            "ai-provenance.json": b"verified receipt",
        }
        for name, contents in files.items():
            (staged / name).write_bytes(contents)
        destination = self.out / "first-delivery"
        with lease(destination.parent / ("." + destination.name + ".cad-create.lock")) as acquired:
            self.assertTrue(acquired)
            with self.assertRaises(BlockingIOError):
                publish_delivery(staged, destination)
            self.assertFalse(destination.exists())

        publish_delivery(staged, destination)
        self.assertEqual({name: (destination / name).read_bytes() for name in files}, files)

    def test_delivery_blocks_competing_publish_until_lock_released(self):
        delivery = self.out / "delivery"
        staged = self.out / "candidate"
        delivery.mkdir()
        staged.mkdir()
        product = "hull.step"
        (delivery / product).write_bytes(b"original hull")
        (staged / product).write_bytes(b"revised hull")

        with lease(delivery / ".cad-publish.lock") as obtained:
            self.assertTrue(obtained)
            with self.assertRaises(BlockingIOError):
                publish_delivery(staged, delivery)
            self.assertEqual((delivery / product).read_bytes(), b"original hull")
            self.assertEqual((staged / product).read_bytes(), b"revised hull")

        publish_delivery(staged, delivery)
        self.assertEqual((delivery / product).read_bytes(), b"revised hull")

    def test_rejected_provider_response_preserves_delivery(self):
        report = self.generate()
        run = Path(report["directory"])
        response = run / report["attempts"][0]["directory"] / "response.txt"
        response.write_bytes(response.read_bytes() + b"\n")
        existing = self.out / "accepted-delivery"
        existing.mkdir()
        prior = {
            name: ("previous " + name).encode()
            for name in ("program.json", "local_input.json", "result.json", "ai-provenance.json")
        }
        for name, contents in prior.items():
            (existing / name).write_bytes(contents)
        fresh = self.out / "first-delivery"
        for destination in (existing, fresh):
            with self.subTest(destination=destination.name):
                with self.assertRaisesRegex(ValueError, "Altered response.txt"):
                    build(self.out / "hull.iges", run, destination, views=False)
        self.assertEqual({p.name: p.read_bytes() for p in existing.iterdir()}, prior)
        self.assertFalse(fresh.exists())

    def test_same_drawing_reuses_repair_and_rechecks_every_prefix(self):
        def check(program):
            if program["stages"][-1]["ops"][0]["id"] == "section_ga":
                raise DesignError("Revise this station selection.")

        first = self.generate(check_stage=check, attempts=2)
        self.assertEqual(self.calls, ["GA", "GA", "DETAIL", "PRODUCTION", "OUTFIT"])
        self.calls.clear()
        checked = []
        resumed = self.generate(
            resume=first["directory"],
            check_stage=lambda prefix: checked.append(prefix["stages"][-1]["id"]),
        )
        self.assertEqual(resumed["program"], first["program"])
        self.assertEqual(checked, list(STAGES))
        self.assertEqual(self.calls, [])
        attempt = resumed["attempts"][0]
        self.assertEqual(Path(attempt["original_provider_attempt"]).name, "GA-2")
        content = json.loads(
            (
                Path(resumed["directory"]) / attempt["directory"] / "request.json"
            ).read_bytes()
        )
        self.assertIn(
            "previous_stage_response", json.loads(content["messages"][1]["content"])
        )

    def test_rejected_response_can_pass_a_corrected_geometry_check(self):
        rejected = self.generate(attempts=1, check_stage=lambda _: False)
        self.assertEqual(rejected["status"], "failed")
        self.calls.clear()
        resumed = self.generate(
            resume=rejected["directory"], check_stage=lambda _: True
        )
        self.assertEqual(resumed["status"], "validated")
        self.assertEqual(self.calls, ["DETAIL", "PRODUCTION", "OUTFIT"])

    def test_changed_stage_and_its_changed_prefix_get_fresh_requests(self):
        first = self.generate(stage_hints={"PRODUCTION": "Initial plate selection."})
        self.calls.clear()
        resumed = self.generate(
            resume=first["directory"],
            stage_hints={"PRODUCTION": "Use the revised plate selection."},
        )
        self.assertEqual(resumed["status"], "validated")
        self.assertEqual(self.calls, ["PRODUCTION", "OUTFIT"])
        self.assertTrue(
            resumed["program"]["stages"][2]["ops"][0]["id"].endswith("_revised")
        )

    def test_rejects_foreign_original_requests_even_with_consistent_local_hashes(self):
        run = Path(
            self.generate(stage_hints={"GA": "Governing sections."})["directory"]
        )
        report = json.loads((run / "result.json").read_bytes())
        attempt = report["attempts"][0]
        folder = run / attempt["directory"]
        original = json.loads((folder / "request.json").read_bytes())
        receipt = json.loads((folder / "receipt.json").read_bytes())
        for field, replacement in (
            ("drawing", "Another drawing."),
            ("source", {"kind": "other"}),
            ("requested_stage", "DETAIL"),
            ("drawing_acceptance_at_this_stage", "Different release."),
            ("operations", {}),
            ("system", "A different system instruction."),
            ("reasoning_effort", "max"),
        ):
            with self.subTest(field=field):
                request = deepcopy(original)
                if field == "system":
                    request["messages"][0]["content"] = replacement
                elif field == "reasoning_effort":
                    request[field] = replacement
                else:
                    prompt = json.loads(request["messages"][1]["content"])
                    prompt[field] = replacement
                    request["messages"][1]["content"] = json.dumps(prompt)
                raw = json.dumps(request).encode()
                (folder / "request.json").write_bytes(raw)
                receipt["request_sha256"] = attempt["sha256"]["request.json"] = sha256(
                    raw
                ).hexdigest()
                raw_receipt = json.dumps(receipt).encode()
                (folder / "receipt.json").write_bytes(raw_receipt)
                attempt["sha256"]["receipt.json"] = sha256(raw_receipt).hexdigest()
                (run / "result.json").write_text(json.dumps(report), encoding="utf8")
                with self.assertRaisesRegex(
                    DesignError, "original request|original instructions"
                ):
                    self.generate(resume=run, stage_hints={"GA": "Governing sections."})
        self.assertEqual(self.calls, list(STAGES))

    def test_rejects_changed_or_transplanted_receipt(self):
        run = Path(self.generate()["directory"])
        report = json.loads((run / "result.json").read_bytes())
        first, second = report["attempts"][:2]
        raw = (run / second["directory"] / "receipt.json").read_bytes()
        (run / first["directory"] / "receipt.json").write_bytes(raw)
        with self.assertRaisesRegex(DesignError, "changed"):
            self.generate(resume=run)
        first["sha256"]["receipt.json"] = sha256(raw).hexdigest()
        (run / "result.json").write_text(json.dumps(report), encoding="utf8")
        with self.assertRaisesRegex(DesignError, "different request or response"):
            self.generate(resume=run)
        self.assertEqual(self.calls, list(STAGES))


if __name__ == "__main__":
    unittest.main()
