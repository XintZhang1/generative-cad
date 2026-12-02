import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from workflow_feedback import (
    FeedbackStore,
    PUBLIC_KCS,
    ROOT,
    identity,
    known_family,
    project_payload,
)


class WorkflowFeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.store = FeedbackStore(self.directory / "feedback.sqlite")

    def row(self, split="train"):
        return next(
            r
            for r in known_family(f"synthetic:cae_prep:{split}:41")
            if r["target"][0] == "OP.name_load_region"
        )

    def test_retry_redaction_and_independent_acceptance(self):
        row = self.row()
        key = self.store.record(
            row, row["rejected"], "local-checkpoint", "kernel", share=True
        )
        self.assertEqual(
            self.store.record(
                row, row["rejected"], "local-checkpoint", "kernel", share=True
            ),
            key,
        )
        with self.assertRaisesRegex(ValueError, "opt-in"):
            self.store.reconnect(None)

        class TestTransport:
            attempts = 0

            def generate(inner, mode, instruction, payload):
                self.assertEqual(mode, "teacher")
                self.assertEqual(
                    payload, {"visible": row["context"], "candidate": row["rejected"]}
                )
                inner.attempts += 1
                if inner.attempts == 1:
                    raise ConnectionError("offline")
                return {"proposed": row["target"], "diagnosis": "region"}

        transport = TestTransport()
        self.assertEqual(
            self.store.reconnect(transport, allow_synthetic_teacher=True)[0][1],
            "retryable",
        )
        self.assertEqual(self.store.pending(), [key])
        self.assertEqual(
            self.store.reconnect(transport, allow_synthetic_teacher=True)[0][2], "pass"
        )
        self.assertEqual(self.store.pending(), [])
        destination = self.directory / "pairs.jsonl"
        self.assertEqual(self.store.export(destination), 1)
        self.assertEqual(
            json.loads(destination.read_bytes())["source"], "deepseek_teacher"
        )
        self.store.review(
            key, "codex_design_proxy", "undo", reason="re-open the design decision"
        )
        self.assertEqual(self.store.export(destination), 0)

    def test_user_text_stays_local_and_heldout_evidence_is_excluded(self):
        row = self.row()
        private = {**row, "context": [*row["context"], "confidential project note"]}
        key = self.store.record(private, row["target"], "checkpoint", "kernel")
        receipt = self.directory / "native-result.json"
        receipt.write_text('{"native_valid": true}', encoding="utf8")
        self.store.observe_execution(key, row["target"], "pass", "occt-replay", receipt)
        with self.store.connect() as db:
            observed = self.store.last(db, key, "runtime_outcome")
            self.assertEqual(observed["kernel_version"], "kernel")
            self.assertEqual(len(observed["evidence_sha256"]), 64)
        with self.assertRaisesRegex(ValueError, "registered synthetic"):
            self.store.record(
                private, row["target"], "checkpoint", "kernel", share=True
            )
        self.assertEqual(self.store.pending(), [])
        row = self.row("test")
        key = self.store.record(row, row["rejected"], "checkpoint", "kernel")
        self.store.review(
            key, "codex_design_proxy", "edit", row["target"], "specified load site"
        )
        self.assertEqual(self.store.export(self.directory / "pairs.jsonl"), 0)

    def test_algebraically_equivalent_edit_not_exported_as_error(self):
        row = next(
            r
            for r in known_family("synthetic:penetration:train:223")
            if r["target"][0] == "OP.derive_bore"
        )
        op, expr, a, b = row["target"]
        key = self.store.record(row, [op, expr, b, a], "checkpoint", "kernel")
        self.store.review(
            key, "codex_design_proxy", "edit", row["target"], "reorder operands"
        )
        self.assertEqual(self.store.export(self.directory / "pairs.jsonl"), 0)

    def test_project_teacher_requires_matching_family_and_per_episode_permission(self):
        row = {**self.row(), "split": "deployment", "family": "deployment:private_yard"}
        key = self.store.record(row, row["rejected"], "local-private-model", "kernel")
        self.store.review(
            key,
            "human_designer",
            "edit",
            row["target"],
            "confidential project revision",
        )
        calls = []

        class OfflineTransport:
            def generate(inner, mode, instruction, payload):
                calls.append(payload)
                return {"proposed": row["target"], "diagnosis": "region"}

        transport = OfflineTransport()
        self.assertEqual(
            self.store.reconnect(transport, allow_project=row["family"]), []
        )
        with self.assertRaises(ValueError):
            self.store.authorize_project(key, "deployment:another")
        self.store.authorize_project(key, row["family"])
        self.assertEqual(
            self.store.reconnect(transport, allow_synthetic_teacher=True), []
        )
        self.assertEqual(
            self.store.reconnect(transport, allow_project="deployment:another"), []
        )
        self.store.authorize_project(key, row["family"], enabled=False)
        self.assertEqual(self.store.pending(), [])
        self.store.authorize_project(key, row["family"])
        self.assertEqual(
            self.store.reconnect(transport, allow_project=row["family"]),
            [[key, "reviewed", "unverified"]],
        )
        self.assertEqual(
            calls, [{"visible": row["context"], "candidate": row["rejected"]}]
        )
        self.assertNotIn("private", json.dumps(calls))

    def test_symbolic_projection_stays_within_the_closed_token_grammar(self):
        base = {**self.row(), "family": "deployment:plant", "split": "deployment"}
        for token in (
            "S0 S1",
            "S999",
            "17.25",
            "c:/private/drawing.step",
            "confidential",
            "KERNEL",
            "ROLE.customer",
        ):
            with self.subTest(token=token):
                row = {**base, "context": [*base["context"], token]}
                key = self.store.record(row, base["target"], "model", "kernel")
                with self.assertRaises(ValueError):
                    self.store.authorize_project(key, row["family"])
        for tokens in (
            ["OP.name_load_region", "0.002"],
            ["OP.mate_plane", "S1", "S2", "S3"],
            ["OP.FINISH", "S1"],
        ):
            with self.assertRaises(ValueError):
                project_payload({**base, "candidate": tokens})
        with self.assertRaises(ValueError):
            project_payload(
                {**base, "candidate": base["target"], "context": ["TASK"] * 129}
            )
        for domain in ("penetration", "assembly", "cae_prep"):
            for row in known_family(f"synthetic:{domain}:train:41"):
                self.assertEqual(
                    project_payload({**row, "candidate": row["target"]})["visible"],
                    row["context"],
                )

    def test_field_correction_needs_separate_admission_and_pinned_local_replay(self):
        import cadquery as cq

        row = next(
            r
            for r in known_family("synthetic:cae_prep:train:41")
            if r["target"][0] == "OP.name_load_region"
        )
        row = {**row, "split": "deployment", "family": "deployment:bench"}
        # This test adapter independently tests the referenced location against a native CAD solid.
        locations = {row["target"][1]: (0, 0, 0), row["rejected"][1]: (1, 0, 0)}
        fixture = cq.Workplane("XY").box(1, 1, 1).val()

        def replay(ep, action):
            good = (
                action[0] == "OP.name_load_region"
                and action[1] in locations
                and fixture.isInside(cq.Vector(*locations[action[1]]))
            )
            return {
                "status": "pass" if good else "fail",
                "method": "OCCT point membership on registered station",
                "fixture_sha256": identity(
                    {"fixture": "unit cube at origin", "locations": locations}
                ),
            }

        store = FeedbackStore(
            self.store.path, project_verifiers={(row["family"], row["domain"]): replay}
        )
        key = store.record(row, row["rejected"], "model", "OCP")
        store.review(key, "human_designer", "edit", row["target"], "drawing correction")
        receipt = self.directory / "claimed-pass.json"
        receipt.write_text("{}")
        store.observe_execution(key, row["target"], "pass", "arbitraryReceipt", receipt)
        pairs = self.directory / "field.jsonl"
        self.assertEqual(store.export(pairs), 0)
        store.admit_training(row["family"])
        self.assertEqual(self.store.export(pairs), 0)
        self.assertEqual(store.export(pairs), 1)
        out = json.loads(pairs.read_bytes())
        self.assertEqual((out["split"], out["original_split"]), ("train", "deployment"))
        self.assertEqual(
            out["checks"]["chosen"]["action_sha256"], identity(row["target"])
        )
        self.assertEqual(
            out["checks"]["chosen"]["fixture_sha256"],
            out["checks"]["rejected"]["fixture_sha256"],
        )
        store.review(key, "human_designer", "undo")
        self.assertEqual(store.export(pairs), 0)
        with self.assertRaises(ValueError):
            store.record({**row, "split": "test"}, row["target"], "model", "OCP")
        held = {**row, "split": "val", "family": "deployment:held"}
        store.record(held, held["target"], "model", "OCP")
        with self.assertRaises(ValueError):
            store.admit_training(held["family"])

    def test_public_kcs_permanently_excluded(self):
        with self.assertRaises(ValueError):
            self.store.admit_training(PUBLIC_KCS)
        with self.assertRaises(ValueError):
            self.store.record(
                {**self.row(), "family": PUBLIC_KCS, "split": "train"},
                ["OP.FINISH"],
                "m",
                "k",
            )

    @unittest.skipUnless(
        (ROOT / "data/ship-kcs/KCS_hull_SVA.igs").is_file(), "public KCS hull required"
    )
    def test_public_kcs_uses_local_source_and_native_kernel(self):
        from workflow_native_eval import public_kcs_rows

        row = next(r for r in public_kcs_rows() if r["context"][-1] == "HISTORY")
        ctx = row["context"]
        kernel = ctx[ctx.index("KERNEL") + 1 :]
        role = ctx[2].split(".")[1]
        route = kernel[kernel.index("ROLE." + role) + 1]
        host = kernel[kernel.index("HOST") + 2]
        key = self.store.record(row, ["OP.locate_crossing", route, host], "m", "k")
        with self.store.connect() as db:
            replay = self.store.last(db, key, "replay")
        self.assertEqual(
            (replay["status"], replay["method"]),
            ("pass", "public_kcs_occt_and_symbolic_rebindings"),
        )
        self.assertEqual(self.store.export(self.directory / "heldout.jsonl"), 0)
