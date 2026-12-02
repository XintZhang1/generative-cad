import json
from pathlib import Path
import subprocess
import sys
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

    def test_eos_is_part_of_identity_and_gates_all_feedback_paths(self):
        row = self.row()
        keys = [
            self.store.record(row, row["rejected"], "m", "k", ended=ended, share=True)
            for ended in (False, None, True)
        ]
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(self.store.pending(), [keys[2]])
        for key in keys:
            self.store.review(key, "human_designer", "accept")
            self.store.review(key, "human_designer", "edit", row["target"])
        with self.store.connect() as db:
            for key in keys[:2]:
                self.assertIsNone(self.store.last(db, key, "replay"))
                ep = self.store.episode(db, key)
                self.assertEqual(
                    self.store.verify(ep, row["target"])["status"], "unverified"
                )
        receipt = self.directory / "receipt.json"
        receipt.write_text("{}")
        with self.assertRaisesRegex(ValueError, "boundary"):
            self.store.observe_execution(
                keys[0], row["rejected"], "pass", "native", receipt
            )
        pairs = self.directory / "pairs.jsonl"
        self.assertEqual(self.store.export(pairs), 1)
        pair = json.loads(pairs.read_bytes())
        self.assertEqual(pair["episode_id"], keys[2])
        self.assertIs(pair["candidate_ended"], True)
        for flag in (1, "false"):
            with self.assertRaisesRegex(ValueError, "boolean"):
                self.store.record(row, row["target"], "m", "k", ended=flag)

    def test_legacy_replay_and_consent_cannot_supply_missing_eos(self):
        from workflow_feedback import POLICY, canonical

        row = self.row()
        old = {k: row[k] for k in ("split", "domain", "family", "context")}
        old.update(
            schema="workflow-feedback/1",
            candidate=row["rejected"],
            model_version="m",
            kernel_version="k",
            origin="local_model",
        )
        key = identity(old)
        with self.store.connect() as db:
            db.execute("INSERT INTO episodes VALUES(?,?)", (key, canonical(old)))
            self.store.event(db, key, "consent", {"policy": POLICY})
            self.store.event(
                db, key, "replay", {"action": row["target"], "status": "pass"}
            )
            self.store.event(
                db,
                key,
                "review",
                {
                    "actor": "human_designer",
                    "decision": "edit",
                    "chosen": row["target"],
                },
            )
        self.assertEqual(self.store.reconnect(None, allow_synthetic_teacher=True), [])
        self.assertEqual(self.store.export(self.directory / "legacy.jsonl"), 0)
        with self.store.connect() as db:
            self.assertEqual(self.store.episode(db, key), old)

    def test_direct_manual_record_requires_an_explicit_boundary(self):
        row = self.row()
        sample = self.directory / "manual.json"
        data = {
            **row,
            "candidate": row["rejected"],
            "model_version": "manual",
            "kernel_version": "k",
        }
        for has_boundary in (False, True):
            if has_boundary:
                data["ended"] = True
            sample.write_text(json.dumps(data))
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "workflow_feedback.py"),
                    "--db",
                    str(self.store.path),
                    "record",
                    str(sample),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            key = result.stdout.strip()
            with self.store.connect() as db:
                ep = self.store.episode(db, key)
                self.assertEqual(ep["origin"], "manual_action")
                self.assertIs(ep["ended"], True if has_boundary else None)
                self.assertEqual(
                    self.store.last(db, key, "replay") is not None, has_boundary
                )

    def test_runtime_cli_retains_syntactically_valid_budget_exhaustion(self):
        import torch
        from workflow_decoder import WorkflowDecoder
        from workflow_runtime import PAD, UNKNOWN, START, END, WorkflowPredictor

        vocab = [PAD, UNKNOWN, START, END, "OP.FINISH", "TASK", "KERNEL", "HISTORY"]
        arch = {"width": 8, "layers": 1, "heads": 1, "context": 128}
        model = WorkflowDecoder(len(vocab), **arch)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.norm.weight.fill_(1)
            model.word.weight[vocab.index(START), 0] = 1
            model.word.weight[vocab.index("OP.FINISH"), 0] = 2
        row = self.row()
        prediction = {"tokens": ["OP.FINISH"], "ended": False}
        self.assertEqual(
            WorkflowPredictor(model, vocab, 128, "cpu", 1).predict(row["context"]),
            prediction,
        )
        checkpoint = self.directory / "model.pt"
        torch.save(
            {
                "vocab": vocab,
                "architecture": arch,
                "weights": model.state_dict(),
                "output_limit": 1,
            },
            checkpoint,
        )
        inputs = self.directory / "inputs.jsonl"
        inputs.write_text(json.dumps(row) + "\n")
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "workflow_runtime.py"),
                str(checkpoint),
                str(inputs),
                "--feedback-db",
                str(self.store.path),
                "--share-synthetic",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        entry = json.loads(result.stdout)
        self.assertEqual({k: entry[k] for k in prediction}, prediction)
        key = entry["episode_id"]
        with self.store.connect() as db:
            ep = self.store.episode(db, key)
            self.assertIs(ep["ended"], False)
            self.assertEqual(ep["candidate"], ["OP.FINISH"])
            self.assertIsNone(self.store.last(db, key, "replay"))
        self.assertEqual(self.store.pending(), [])

    def test_retry_redaction_and_independent_acceptance(self):
        row = self.row()
        key = self.store.record(
            row, row["rejected"], "local-checkpoint", "kernel", ended=True, share=True
        )
        self.assertEqual(
            self.store.record(
                row,
                row["rejected"],
                "local-checkpoint",
                "kernel",
                ended=True,
                share=True,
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
        key = self.store.record(
            private, row["target"], "checkpoint", "kernel", ended=True
        )
        receipt = self.directory / "native-result.json"
        receipt.write_text('{"native_valid": true}', encoding="utf8")
        self.store.observe_execution(key, row["target"], "pass", "occt-replay", receipt)
        with self.store.connect() as db:
            observed = self.store.last(db, key, "runtime_outcome")
            self.assertEqual(observed["kernel_version"], "kernel")
            self.assertEqual(len(observed["evidence_sha256"]), 64)
        with self.assertRaisesRegex(ValueError, "registered synthetic"):
            self.store.record(
                private, row["target"], "checkpoint", "kernel", ended=True, share=True
            )
        self.assertEqual(self.store.pending(), [])
        row = self.row("test")
        key = self.store.record(
            row, row["rejected"], "checkpoint", "kernel", ended=True
        )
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
        key = self.store.record(
            row, [op, expr, b, a], "checkpoint", "kernel", ended=True
        )
        self.store.review(
            key, "codex_design_proxy", "edit", row["target"], "reorder operands"
        )
        self.assertEqual(self.store.export(self.directory / "pairs.jsonl"), 0)

    def test_project_teacher_requires_matching_family_and_per_episode_permission(self):
        row = {**self.row(), "split": "deployment", "family": "deployment:private_yard"}
        key = self.store.record(
            row, row["rejected"], "local-private-model", "kernel", ended=True
        )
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
                key = self.store.record(
                    row, base["target"], "model", "kernel", ended=True
                )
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
        key = store.record(row, row["rejected"], "model", "OCP", ended=True)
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
            store.record(
                {**row, "split": "test"}, row["target"], "model", "OCP", ended=True
            )
        held = {**row, "split": "val", "family": "deployment:held"}
        store.record(held, held["target"], "model", "OCP", ended=True)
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
        key = self.store.record(
            row, ["OP.locate_crossing", route, host], "m", "k", ended=True
        )
        with self.store.connect() as db:
            replay = self.store.last(db, key, "replay")
        self.assertEqual(
            (replay["status"], replay["method"]),
            ("pass", "public_kcs_occt_and_symbolic_rebindings"),
        )
        self.assertEqual(self.store.export(self.directory / "heldout.jsonl"), 0)
