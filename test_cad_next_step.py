from io import StringIO
import json
from pathlib import Path
from threading import Event
from unittest import TestCase, skipUnless

import torch

from cad_cpu_loop import compact_runtime
from cad_kernel_loop import NativePassage, PassageSession
from cad_next_step import LocalNextStep, serve
from workflow_design_fixture import load_fixture


class ProtocolTests(TestCase):
    def test_bad_json_does_not_terminate_the_pipe(self):
        client = LocalNextStep(None, None)
        self.addCleanup(client.close)
        inp = StringIO('{bad json\n[]\n{"op":"other"}\n{"op":"quit"}\n{"op":"state"}\n')
        out = StringIO()
        serve(client, inp, out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(
            [r.get("code") for r in replies],
            ["INVALID_JSON", "EXPECTED_OBJECT", "UNKNOWN_OPERATION", None],
        )
        self.assertEqual(replies[-1]["status"], "closed")


CHECKPOINT = Path(__file__).parent / "out/workflow-decoder/compact-cpu-int8.pt"
KCS = Path(__file__).parent / "data/ship-kcs/KCS_hull_SVA.igs"


@skipUnless(
    CHECKPOINT.is_file() and KCS.is_file(),
    "Requires the frozen local INT8 and KCS fixture",
)
class NativeProtocolTests(TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        cls.engine, _ = compact_runtime(CHECKPOINT)
        cls.fixture = load_fixture("kcs")

    def setUp(self):
        self.session = PassageSession(NativePassage(self.fixture))
        self.client = LocalNextStep(self.engine, self.session)
        self.addCleanup(self.client.close)

    def send(self, op, **fields):
        return self.client.handle({"op": op, **fields})

    def test_role_cache_current_parent_opaque_tickets_and_edit(self):
        self.assertEqual(
            self.send("feedback", rating="accept")["code"], "NO_FEEDBACK_TARGET"
        )
        self.assertEqual(
            self.send("next", priority="wash_release")["code"], "ADAPTER_REQUIRED"
        )
        self.send("precompute")
        self.send("wait")
        first = self.send("next", role="ballast")
        other = self.send("next", role="service_water")
        self.assertEqual(first["source"], "precomputed")
        self.assertNotEqual(other["tokens"], first["tokens"])
        self.assertNotIn("program", first)
        self.assertEqual(
            self.send("choose", ticket="123")["code"], "UNKNOWN_OR_STALE_TICKET"
        )
        self.assertEqual(
            self.send("feedback", rating="reject", ticket=other["ticket"])["target"],
            "proposal",
        )
        self.send("choose", ticket=first["ticket"])
        self.assertEqual(
            self.send("choose", ticket=other["ticket"])["code"],
            "UNKNOWN_OR_STALE_TICKET",
        )
        self.assertEqual(
            self.send("feedback", rating="accept")["tokens"], first["tokens"]
        )
        second = self.send("next")
        self.assertEqual(second["source"], "precomputed")
        edited = self.send("edit", station_m=self.fixture.scene.station + 0.05)
        self.assertEqual(edited["depth"], 1)
        self.assertNotEqual(edited["revision"], second["revision"])
        self.assertEqual(
            self.send("choose", ticket=second["ticket"])["code"],
            "UNKNOWN_OR_STALE_TICKET",
        )
        self.assertEqual(self.send("next")["source"], "generated")
        self.assertEqual(
            self.send("apply", tokens=["OP.derive_bore", "REL.sum", "?", "S99"])[
                "status"
            ],
            "error",
        )
        self.assertEqual(self.send("state")["depth"], 1)

    def test_committed_wrong_dependency_requires_user_revision(self):
        scene = self.fixture.scene
        ref, correct = scene.route_symbols["ballast"]
        _, incorrect = scene.route_symbols["service_water"]
        self.send("apply", tokens=["OP.locate_crossing", ref, scene.host])
        wrong = self.send(
            "apply",
            tokens=["OP.derive_bore", "REL.sum", incorrect, scene.allowance_symbol],
        )
        self.assertEqual(wrong["depth"], 2)
        blocked = self.send("next")
        self.assertEqual(blocked["required_edit"]["step_index"], 1)
        self.assertEqual(blocked["diagnostic"]["code"], "KERNEL_EDIT_CHECK_FAILED")
        fix = self.send(
            "revise",
            step_index=1,
            tokens=["OP.derive_bore", "REL.sum", correct, scene.allowance_symbol],
        )
        self.assertNotEqual(fix["revision"], wrong["revision"])
        rec = self.send("next")
        self.assertEqual(rec["tokens"][0], "OP.cut_passage")
        self.assertEqual(
            len(self.send("choose", ticket=rec["ticket"])["passed_edits"]), 4
        )

    def test_queued_job_cannot_publish_after_revision_change(self):
        release = Event()
        self.client.worker.submit(release.wait)
        try:
            self.assertEqual(self.send("precompute")["status"], "pending")
            self.assertEqual(self.send("next", role="ballast")["status"], "pending")
            edited = self.send("edit", station_m=self.fixture.scene.station - 0.05)
        finally:
            release.set()
        self.send("wait")
        rec = self.send("next", role="ballast")
        self.assertEqual(rec["source"], "generated")
        self.assertEqual(rec["revision"], edited["revision"])

    def test_manually_chosen_step_can_reuse_an_inflight_ancestor_plan(self):
        gate = Event()
        self.client.worker.submit(gate.wait, 5)
        try:
            self.send("precompute")
            scene = self.fixture.scene
            crossing = [
                "OP.locate_crossing",
                scene.route_symbols["ballast"][0],
                scene.host,
            ]
            self.assertEqual(self.send("apply", tokens=crossing)["depth"], 1)
            self.assertEqual(self.send("next")["status"], "pending")
        finally:
            gate.set()
        self.send("wait")
        rec = self.send("next")
        self.assertEqual(rec["source"], "precomputed")
        self.assertEqual(rec["tokens"][0], "OP.derive_bore")
