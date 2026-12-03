from concurrent.futures import Future
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from cad_cpu_loop import compact_runtime
from cad_kernel_loop import NativePassage, Node, PassageSession, View
from cad_cpu_session import LocalNextStep, position, serve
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

    def test_reject_during_precompute_then_find_same_service_or_abstain(self):
        base = Node(View("r", 1.0, ()), (), (), 6, 0, 10.0)
        scene = SimpleNamespace(
            route_symbols={"water": ("W", "Dw"), "ballast": ("B", "Db")},
            allowance_symbol="A",
        )
        session = SimpleNamespace(
            current=base,
            kernel=SimpleNamespace(
                scene=scene, context=lambda n: ["TASK", "KERNEL", "HISTORY"]
            ),
        )
        ballast = replace(base, steps=(("OP.locate_crossing", "B", "H"),))
        water = replace(base, steps=(("OP.locate_crossing", "W", "H"),))
        bore = replace(base, steps=(("OP.derive_bore", "REL.sum", "Db", "A"),))
        swap = replace(base, steps=(("OP.derive_bore", "REL.sum", "A", "Db"),))
        calls = []

        def terminal(first, role):
            end = replace(
                first, steps=first.steps + (("OP.FINISH",),), passed_edits=("current",)
            )
            return [first, end], {"events": [], "selected_service": role}

        def propose(engine, session, start, role, *, horizon, **kwargs):
            if horizon > 1:
                return terminal(start, role)
            sequence = [
                water,
                ballast,
                ballast,
                water,
                bore,
                bore,
                swap,
                ballast,
                water,
                swap,
            ]
            chosen = sequence[min(len(calls), len(sequence) - 1)]
            calls.append(chosen)
            return [base, chosen], {"events": []}

        scored = []

        class Adapter:
            def scores(self, engine, context, actions):
                scored.append([list(a) for a in actions])
                return [int(a[1] == "B") for a in actions]

        client = LocalNextStep(None, session, Adapter(), propose=propose)
        self.addCleanup(client.close)

        def call(op, **fields):
            return client.handle({"op": op, **fields})

        # A cached water passage returned under the ballast focus cannot service a ballast request.
        mislabeled = Future()
        suffix, result = terminal(water, "water")
        mislabeled.set_result({"ballast": ([base, *suffix], result)})
        client.jobs[position(base)] = mislabeled
        self.assertEqual(
            call("next", priority="trim_transfer")["code"], "NO_VERIFIED_STEP"
        )
        # Foreground also initially generates the wrong route. Only the correct second draw is offered.
        first = call("next", role="ballast")
        self.assertEqual(first["tokens"], list(ballast.steps[-1]))
        self.assertEqual(len(calls), 2)
        future = Future()
        client.jobs[position(base)] = future
        self.assertEqual(
            call("feedback", rating="reject", ticket=first["ticket"])["status"],
            "feedback",
        )
        self.assertEqual(
            call("choose", ticket=first["ticket"])["code"], "UNKNOWN_OR_STALE_TICKET"
        )
        self.assertEqual(
            call("apply", tokens=list(ballast.steps[-1]), ticket=first["ticket"])[
                "code"
            ],
            "UNKNOWN_OR_STALE_TICKET",
        )
        self.assertEqual(call("next", role="ballast")["status"], "pending")
        tail, result = terminal(ballast, "ballast")
        # Water has a valid first step and a failed suffix; the priority adapter only sees ballast.
        future.set_result(
            {
                "ballast": ([base, *tail], result),
                "water": ([base, water], {"selected_service": "water", "events": []}),
            }
        )
        call("wait")
        second = call("next", priority="trim_transfer")
        self.assertEqual(second["scored_alternatives"], 1)
        self.assertEqual(second["verification"], "complete_native_suffix")
        self.assertEqual(second["tokens"], list(bore.steps[-1]))
        self.assertEqual(second["selected_service"], "ballast")
        self.assertEqual(scored[-1], [second["tokens"]])
        self.assertNotIn(first["tokens"], scored[-1])
        self.assertEqual(
            call("feedback", rating="reject", ticket=second["ticket"])["status"],
            "feedback",
        )
        blocked = call("next", role="ballast")
        self.assertEqual(blocked["code"], "NO_ALTERNATIVE_IN_BUDGET")
        count = len(calls)
        self.assertEqual(call("next", role="ballast"), blocked)
        self.assertEqual(len(calls), count)
        first_priority = call("next", priority="wash_release")
        self.assertEqual(first_priority["code"], "NO_ALTERNATIVE_IN_BUDGET")
        self.assertIsNone(first_priority["intent_role"])
        self.assertEqual(first_priority["scored_alternatives"], 0)
        # A newly available complete water branch cannot silently change the original order.
        ready = Future()
        water_suffix, water_result = terminal(water, "water")
        ready.set_result({"water": ([base, *water_suffix], water_result)})
        client.jobs[position(base)] = ready
        score_calls = len(scored)
        unavailable = call("next", priority="trim_transfer")
        self.assertEqual(unavailable["code"], "NO_ALTERNATIVE_IN_BUDGET")
        self.assertEqual(unavailable["intent_role"], "ballast")
        self.assertEqual(unavailable["scored_alternatives"], 0)
        self.assertEqual(len(scored), score_calls)
        self.assertEqual(call("next", role="water")["tokens"], list(water.steps[-1]))
        # This priority has no previous service choice. The scorer prefers ballast
        # whenever it sees it, but only the verified water alternative is eligible.
        score_calls = len(scored)
        fresh = call("next", priority="wash_release")
        self.assertEqual(fresh["selected_service"], "water")
        self.assertEqual(scored[score_calls:], [[list(water.steps[-1])]])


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

    def test_choosing_a_verified_alternative_serves_the_entire_native_suffix_from_cache(
        self,
    ):
        scene = self.fixture.scene
        route, od = scene.route_symbols["ballast"]
        program = [
            ["OP.derive_bore", "REL.sum", od, scene.allowance_symbol],
            ["OP.locate_crossing", route, scene.host],
            ["OP.cut_passage", scene.host, route],
            ["OP.FINISH"],
        ]
        calls = []

        def propose(engine, session, start, role, *, horizon, **kwargs):
            calls.append(horizon)
            path = [start]
            for tokens in program[len(start.steps) : len(start.steps) + horizon]:
                path.append(
                    session.prepare(path[-1], {"tokens": tokens, "ended": True})
                )
            return path, {"events": [], "selected_service": role}

        class Adapter:
            def scores(self, engine, context, actions):
                return [int(a[1] == route) for a in actions]

        client = LocalNextStep(self.engine, self.session, Adapter(), propose=propose)
        self.addCleanup(client.close)
        client.handle({"op": "precompute"})
        client.handle({"op": "wait"})
        original = client.handle({"op": "next", "priority": "trim_transfer"})
        self.assertEqual(original["tokens"], program[1])
        client.handle(
            {"op": "feedback", "ticket": original["ticket"], "rating": "reject"}
        )
        first = client.handle({"op": "next", "priority": "trim_transfer"})
        self.assertEqual(first["tokens"], program[0])
        self.assertEqual(first["verification"], "complete_native_suffix")
        self.assertEqual(calls, [1, 5])
        same_role = client.handle({"op": "next", "role": "ballast"})
        self.assertEqual(same_role["ticket"], first["ticket"])
        self.assertEqual(calls, [1, 5])
        client.handle({"op": "choose", "ticket": first["ticket"]})
        for step in program[1:]:
            following = client.handle({"op": "next"})
            self.assertEqual(following["source"], "precomputed")
            self.assertEqual(following["tokens"], step)
            self.assertEqual(
                client.handle({"op": "choose", "ticket": following["ticket"]})[
                    "status"
                ],
                "committed",
            )
        self.assertTrue(self.session.current.finished)
        self.assertEqual(calls, [1, 5])

    def test_apply_with_ticket_and_revision_depth_guards(self):
        root = self.send("state")
        expected = {"revision": root["revision"], "depth": 0}
        scene = self.fixture.scene
        rec = self.send("next", role="ballast")
        # The user manually changes the route on a still-live suggestion.
        tokens = [
            "OP.locate_crossing",
            scene.route_symbols["service_water"][0],
            scene.host,
        ]
        selected = self.send(
            "apply", tokens=tokens, ticket=rec["ticket"], expected=expected
        )
        self.assertEqual(selected["depth"], 1)
        self.assertEqual(self.send("feedback", rating="reject")["target"], "committed")
        self.assertEqual(self.session.current.steps[-1], tuple(tokens))

        def conflicts(expected):
            old = self.session.current
            for op, args in (
                ("apply", {"tokens": tokens}),
                ("revise", {"step_index": 0, "tokens": tokens}),
                ("edit", {"station_m": root["station_m"]}),
            ):
                self.assertEqual(
                    self.send(op, expected=expected, **args)["code"], "STATE_CONFLICT"
                )
                self.assertIs(self.session.current, old)

        conflicts(expected)
        self.assertEqual(
            self.send("apply", ticket=rec["ticket"], tokens=tokens)["code"],
            "UNKNOWN_OR_STALE_TICKET",
        )
        same_depth = {"revision": root["revision"], "depth": 1}
        edited = self.send(
            "edit", expected=same_depth, station_m=root["station_m"] + 0.05
        )
        self.assertEqual(edited["depth"], 1)
        self.assertNotEqual(edited["revision"], root["revision"])
        conflicts(same_depth)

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
