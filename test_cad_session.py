import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from multiprocessing import get_context
import unittest

from cad_environment import CadEnvironment
from cad_session import DesignSession
from case_store import CaseStore
from deepseek_api import DeepSeek, MODEL, ProviderError, ProviderTurn, settings
from history import DesignError
from native_faults import BackendFault
from native_host import NativeHost


ROOT = Path(__file__).resolve().parent
BORE = {"kind": "cad", "step": ["bored", "plane", "hole", ["$bore"]]}
FINISH = {"kind": "finish"}


def sleeve():
    return {
        "document": json.loads(
            (ROOT / "examples/bicycle_pivot_sleeve.json").read_bytes()
        ),
        "reviewer": "test scenario",
    }


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []
        self.encodings = []
        self.call_order = []

    def encode_feedback(self, messages):
        self.call_order.append("encode")
        self.encodings.append(list(messages))
        code = (
            "λ∶"
            + str(len(self.encodings))
            + "§"
            + json.loads(messages[-1]["content"])["evidence"][:9]
        )
        return ProviderTurn(
            None, code, {"model": "test double", "purpose": "environment_encoding"}
        )

    def generate_turn(self, mode, messages):
        self.call_order.append("decide")
        self.requests.append(list(messages))
        action = next(self.actions)
        if callable(action):
            action = action()
        if isinstance(action, Exception):
            raise action
        return ProviderTurn(action, json.dumps(action), {"model": "test double"})


def native_crash(conn, source):
    conn.recv()
    conn.send(("phase", source["component"]))
    os._exit(7)


def controlled_native_exit(conn, control):
    conn.recv()
    conn.send(("ok", ("root", {})))
    conn.recv()
    conn.send(("phase", "cae"))
    control["entered"].set()
    control["release"].wait(12)
    os._exit(23)


class InProcessHost(CadEnvironment):
    def __init__(self, source):
        super().__init__(source["document"])

    def close(self):
        pass

    def discard(self, state):
        pass


class FaultHost(InProcessHost):
    def __init__(self, source):
        self.component = source["component"]
        super().__init__(source)

    def apply(self, state, action):
        raise BackendFault(self.component, "invariant", "Invalid native output")


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = CaseStore(Path(tmp.name) / "store.db")

    def session(self, script, source=None, host=InProcessHost, ahead=2):
        session = DesignSession(
            source or sleeve(),
            self.store,
            provider=script,
            host_factory=host,
            ahead=ahead,
        )
        self.addCleanup(session.transport.thread.join, 12)
        self.addCleanup(session.stop)
        return session

    def test_one_visible_step_then_ready_cached_finish_and_case(self):
        script = Script(BORE, FINISH)
        session = self.session(script)
        with session.cv:
            self.assertTrue(session.cv.wait_for(lambda: len(session.path) == 2, 15))
            hidden = session.path[1].reply["ticket"]
        first = session.next()
        self.assertEqual(first["decision"], BORE)
        self.assertNotIn(hidden, json.dumps(first))
        self.assertEqual(session.next()["ticket"], first["ticket"])
        self.assertEqual(session.observe()["through_bore"]["status"], "unmet")
        with self.assertRaises(DesignError):
            session.accept(hidden)
        self.assertEqual(list(self.store.cases()), [])
        session.accept(first["ticket"])
        final = session.next()
        self.assertEqual(final["ticket"], hidden)
        self.assertEqual(final["decision"], FINISH)
        self.assertTrue(final["ready_when_requested"])
        case_id = session.accept(hidden)["case_id"]
        self.assertEqual(len(script.requests), 2)
        self.assertEqual(script.call_order, ["encode", "decide", "encode", "decide"])
        for req, enc in zip(script.requests, script.encodings):
            memory = json.loads(req[-1]["content"])
            self.assertEqual(memory["event"], "encoded_feedback")
            self.assertEqual(
                memory["evidence"], json.loads(enc[-1]["content"])["evidence"]
            )
            self.assertNotIn("code", memory)
            self.assertEqual(req[-2]["role"], "assistant")
            self.assertTrue(req[-2]["content"].startswith("λ∶"))
            self.assertEqual(req[:-2], enc)
        verified = json.loads(script.encodings[1][-2]["content"])
        self.assertEqual(verified["event"], "path_advanced")
        self.assertEqual(verified["delta"]["set"]["through_bore"]["status"], "verified")
        self.assertEqual(
            json.loads(script.requests[1][-1]["content"])["parent"],
            json.loads(script.requests[0][-1]["content"])["link"],
        )
        cases = list(self.store.cases())
        self.assertEqual([r["id"] for r in cases], [case_id])
        self.assertEqual(cases[0]["proof"]["through_bore"]["status"], "verified")
        self.assertEqual(cases[0]["source"]["reviewer"], "test scenario")
        self.assertIn("$bore", json.dumps(cases[0]))
        result = self.store.search("bicycle through bore", "cadquery-2.8")
        self.assertEqual(result[0]["case_id"], case_id)
        self.assertEqual(self.store.search("bicycle through bore", "passage"), [])

        search = Script({"kind": "search_knowledge", "query": "through bore"}, BORE)
        again = self.session(search, ahead=0)
        self.assertEqual(again.next(15)["decision"], BORE)
        self.assertIn(case_id, search.requests[0][1]["content"])
        feedback = json.loads(search.encodings[1][-2]["content"])
        self.assertEqual(feedback["check"]["matches"][0]["case_id"], case_id)
        self.assertEqual(
            search.requests[0], search.requests[1][: len(search.requests[0])]
        )

    def test_named_reference_drawing_is_checked_before_closing_ticket(self):
        from quality.work_orders import source as reference_source

        cut = {"kind": "cad", "step": ["wrong", "plane", "hole", ["$pocket_width", "$depth"]]}
        session = self.session(Script(cut, FINISH), reference_source("robot_cable_saddle"), ahead=0)
        session.accept(session.next(10)["ticket"])
        ticket = session.next(10)["ticket"]
        with self.assertRaisesRegex(ValueError, "Independent reference drawing failed"):
            session.accept(ticket)
        self.assertFalse(session.loop.closed)
        self.assertFalse(list(self.store.cases()))
        self.assertEqual(session.reject(ticket, "The pocket must have straight sides and rounded ends.")["status"], "rejected")

    def test_edit_discards_inflight_descendant_and_ticket(self):
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def slow():
            entered.set()
            release.wait(12)
            return FINISH

        script = Script(BORE, slow, {"kind": "ask", "question": "Select the new tool."})
        session = self.session(script)
        visible = session.next(15)
        self.assertTrue(entered.wait(10))
        session.edit(
            {"context": "Change tooling and ask before drilling."}, "Use new tools"
        )
        with self.assertRaises(DesignError):
            session.accept(visible["ticket"])
        release.set()
        result = session.next(15)
        self.assertEqual(result["status"], "needs_designer")
        self.assertEqual(result["revision"], 1)
        self.assertIn("new tools", json.dumps(script.requests[-1]))
        self.assertEqual(list(self.store.cases()), [])

    def test_overwritten_action_is_excluded_from_case_and_index(self):
        source = sleeve()
        source["document"].pop("through_bore")
        source["document"].pop("cae_setup")
        source["document"]["context"] = "Complete a hole at the requested diameter."
        session = self.session(Script(BORE, FINISH, FINISH), source, ahead=0)
        session.accept(session.next(15)["ticket"])
        session.edit({"event": {"op": "edit", "target": "bored", "args": ["$outside"]}})
        final = session.next(15)
        self.assertEqual(final["decision"], FINISH)
        self.assertIsNone(session.accept(final["ticket"])["case_id"])
        self.assertFalse(list(self.store.cases()))
        self.assertFalse(self.store.search("hole"))

    def test_retry_encodes_failure_and_keeps_previous_authored_link(self):
        provider = Script(ProviderError("decision unavailable"), BORE)
        session = self.session(provider, ahead=0)
        self.assertEqual(session.next(12)["status"], "provider_error")
        old = json.loads(provider.requests[0][-1]["content"])
        session.retry()
        self.assertEqual(session.next(12)["decision"], BORE)
        new = json.loads(provider.requests[1][-1]["content"])
        self.assertEqual(new["parent"], old["link"])
        self.assertEqual(
            json.loads(provider.encodings[-1][-2]["content"])["phase"], "decision"
        )

    def test_rejection_drops_ready_tail_and_stop_is_idempotent(self):
        script = Script(
            BORE,
            FINISH,
            {"kind": "ask", "question": "What diameter should drive the hole?"},
        )
        session = self.session(script)
        first = session.next(10)
        with session.cv:
            self.assertTrue(session.cv.wait_for(lambda: len(session.path) == 2, 10))
        session.reject(first["ticket"], "Wait for revised supplier drawing")
        with self.assertRaises(DesignError):
            session.accept(first["ticket"])
        self.assertEqual(session.next(10)["status"], "needs_designer")
        self.assertIn("supplier", json.dumps(script.requests[-1]))
        self.assertEqual(session.stop(), session.stop())
        self.assertEqual(session.next()["status"], "stopped")
        self.assertFalse(list(self.store.cases()))

    def test_stop_while_provider_is_active_discards_late_reply(self):
        entered, release = Event(), Event()

        def slow():
            entered.set()
            release.wait(10)
            return BORE

        session = self.session(Script(slow))
        self.assertTrue(entered.wait(5))
        session.stop()
        self.assertFalse(session.worker.is_alive())
        release.set()
        session.transport.thread.join(5)
        physical = self.store.provider_calls(session.id)
        self.assertEqual([c["purpose"] for c in physical], ["environment_encoding", "decision"])
        self.assertTrue(physical[-1]["discarded"])
        self.assertEqual([c["consumed"] for c in physical], [1, 0])
        self.assertIsNotNone(physical[-1]["receipt"])
        self.assertFalse(session.worker.is_alive())
        self.assertFalse(session.path)
        self.assertEqual(self.store.triage(), [])

    def test_typed_incidents_wait_for_stop_for_all_three_components(self):
        for component in ("geometry", "constraints", "cae"):
            source = {**sleeve(), "component": component}
            session = self.session(Script(BORE), source, FaultHost)
            failed = session.next(10)
            self.assertEqual(
                (failed["status"], failed["component"]), ("backend_fault", component)
            )
            self.assertFalse(
                any(r["session"] == session.id for r in self.store.triage())
            )
            self.assertEqual(session.stop()["awaiting_astra"], {component: 1})
        rows = self.store.triage()
        self.assertEqual(
            {r["component"] for r in rows}, {"geometry", "constraints", "cae"}
        )
        self.assertTrue(
            all(
                r["state"] == "awaiting_astra" and r["witness"]["action"] == BORE
                for r in rows
            )
        )
        self.assertEqual(
            len(self.store.past_faults(rows[0]["build"], "cadquery-2.8")), 3
        )
        self.assertEqual(
            self.store.past_faults({"different": "build"}, "cadquery-2.8"), []
        )

    def test_infeasible_load_and_bad_reference_are_design_feedback(self):
        source = sleeve()
        source["document"]["cae_setup"]["normal_force_n"] *= 100
        script = Script(
            {"kind": "cad", "step": ["no", "missing", "hole", ["$bore"]]},
            BORE,
            FINISH,
            {"kind": "ask", "question": "Review the load."},
        )
        session = self.session(script, source, ahead=0)
        first = session.next(10)
        self.assertEqual(first["checked"]["cae"]["status"], "over_limit")
        session.accept(first["ticket"])
        self.assertEqual(session.next(10)["status"], "needs_designer")
        self.assertFalse(session.stop()["awaiting_astra"])
        self.assertFalse(list(self.store.cases()))

    def test_unadopted_speculative_fault_is_retained_separately_at_stop(self):
        class LaterFaultHost(InProcessHost):
            def apply(self, state, action):
                if action.get("step", [""])[0] == "badchild":
                    raise BackendFault("geometry", "kernel_invariant", "test witness")
                return super().apply(state, action)

        child = {"kind": "cad", "step": ["badchild", "bored", "faces", [">Z"]]}
        for adopt in (False, True):
            with self.subTest(adopt=adopt):
                script = Script(
                    BORE, child, {"kind": "ask", "question": "New drawing?"}
                )
                session = self.session(script, host=LaterFaultHost)
                visible = session.next(12)
                with session.cv:
                    self.assertTrue(
                        session.cv.wait_for(lambda: len(session.path) == 2, 10)
                    )
                if adopt:
                    session.accept(visible["ticket"])
                else:
                    session.reject(
                        visible["ticket"], "Withdraw this drilling operation"
                    )
                stop = session.stop()
                expected = "awaiting_astra" if adopt else "speculative_only"
                self.assertEqual(stop[expected], {"geometry": 1})
                rows = [r for r in self.store.triage() if r["session"] == session.id]
                self.assertEqual(rows[0]["state"], expected)
                self.assertTrue(rows[0]["witness"]["required_acceptances"])

    def test_fault_from_already_running_native_work_survives_branch_withdrawal(self):
        entered, release = Event(), Event()

        class RunningHost(InProcessHost):
            def apply(self, state, action):
                entered.set()
                release.wait(10)
                raise BackendFault(
                    "geometry", "native_invariant", "native trial in flight"
                )

        session = self.session(
            Script(BORE, {"kind": "ask", "question": "Use new stock?"}),
            host=RunningHost,
        )
        try:
            self.assertTrue(entered.wait(10))
            session.edit({"context": "Use revised stock"})
        finally:
            release.set()
        self.assertEqual(session.next(12)["status"], "needs_designer")
        stop = session.stop()
        self.assertEqual(stop["speculative_only"], {"geometry": 1})
        self.assertFalse(stop["awaiting_astra"])

    def test_mixed_case_indexes_only_surviving_steps(self):
        src = sleeve()
        src["document"].pop("through_bore")
        src["document"].pop("cae_setup")
        src["document"]["process_environment"] = {
            "processes": ["withdrawn_supplier_process"]
        }
        selected = {"kind": "cad", "step": ["topagain", "bored", "faces", [">Z"]]}
        session = self.session(Script(BORE, selected, FINISH, FINISH), src, ahead=0)
        for expected in (BORE, selected):
            step = session.next(12)
            self.assertEqual(step["decision"], expected)
            session.accept(step["ticket"])
        session.edit({"event": {"op": "edit", "target": "bored", "args": ["$outside"]}})
        finish = session.next(12)
        self.assertEqual(finish["decision"], FINISH)
        self.assertTrue(session.accept(finish["ticket"])["case_id"])
        evidence = self.store.search("faces")[0]["evidence"]
        self.assertEqual(evidence["operations"], ["faces"])
        self.assertEqual(evidence["adopted_steps"], [selected])
        self.assertFalse(evidence["equations"])
        self.assertFalse(self.store.search("withdrawn_supplier_process"))
        self.assertFalse(self.store.search("hole"))

    def test_hard_native_exit_is_attributed_at_last_reported_phase(self):
        with self.assertRaises(BackendFault) as caught:
            NativeHost({"component": "constraints"}, target=native_crash, timeout=20)
        self.assertEqual(
            (caught.exception.component, caught.exception.code),
            ("constraints", "native_process_exit"),
        )

    def test_stop_observes_a_real_crash_in_the_last_native_check(self):
        ctx = get_context("spawn")
        control = {"entered": ctx.Event(), "release": ctx.Event()}
        host = NativeHost(control, target=controlled_native_exit, timeout=20)
        self.addCleanup(host.close)
        errors = []

        def native():
            try:
                host.finish(host.initial)
            except BackendFault as exc:
                errors.append((exc.component, exc.code))

        running = Thread(target=native)
        stopping = Thread(target=host.close)
        running.start()
        try:
            self.assertTrue(control["entered"].wait(10))
            stopping.start()
            self.assertTrue(host.closing.wait(10))
        finally:
            control["release"].set()
        running.join(10)
        stopping.join(10)
        self.assertFalse(stopping.is_alive())
        self.assertEqual(errors, [("cae", "native_process_exit")])

    def test_native_worker_and_paged_local_tolerances(self):
        host = NativeHost(sleeve())
        self.addCleanup(host.close)
        current = host.initial
        old = host.observe(current)
        page = host.inspect(
            current, {"kind": "inspect", "target": "topology/blank/edges/0"}
        )
        self.assertGreater(page["count"], 0)
        self.assertGreaterEqual(page["rows"][0]["tolerance_m"], 1e-5)
        child = host.apply(current, BORE)
        self.assertEqual(old["through_bore"]["status"], "unmet")
        self.assertEqual(host.observe(child)["through_bore"]["status"], "verified")
        host.commit(child)
        self.assertEqual(host.finish(child)["cae"]["status"], "within_limit")

    def test_provider_contract_discards_hidden_text(self):
        for encoding in (True, False):
            payload = settings(4096, encoding=encoding)
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            self.assertNotIn("reasoning_effort", payload)
            self.assertEqual("response_format" in payload, not encoding)
        envelope = {
            "id": "r",
            "model": MODEL,
            "choices": [{"finish_reason": "stop", "message": {"content": "§θ|1→Ω"}}],
        }
        self.assertEqual(DeepSeek.decode(envelope, {}, encoding=True), (None, "§θ|1→Ω"))
        envelope["choices"][0]["message"] = {
            "content": json.dumps(FINISH),
            "reasoning_content": "private-token",
        }
        with self.assertRaises(ProviderError):
            DeepSeek.decode(envelope, {})
        with self.assertRaises(ProviderError):
            DeepSeek.decode({**envelope, "model": "other"}, {})

    def test_failed_reference_is_encoded_before_repair_and_checkpoint_carries_code(
        self,
    ):
        from environment_trace import checkpoint
        from environment_codec import feedback_request

        actions = Script(
            {"kind": "cad", "step": ["x", "missing", "hole", ["$bore"]]}, BORE
        )
        session = self.session(actions, ahead=0)
        self.assertEqual(session.next(12)["decision"], BORE)
        self.assertEqual(actions.call_order, ["encode", "decide", "encode", "decide"])
        diag = json.loads(actions.encodings[-1][-2]["content"])
        self.assertEqual(diag["event"], "check_failed")
        self.assertFalse(diag["committed"])
        memory = json.loads(actions.requests[-1][-1]["content"])
        compact = checkpoint(actions.requests[-1], "CAD", session.observe(), budget=1)
        batch = feedback_request(compact, 0)
        self.assertEqual(batch[1], memory["link"])
        self.assertEqual(actions.requests[-1][-2]["content"], json.loads(compact[1]["content"])["code"])
        self.assertIn("snapshot", [e["event"] for e in batch[3]])
        self.assertEqual(batch[3][-1]["prior"], diag)

    def test_encoding_failure_cannot_fall_through_to_decision(self):
        class OfflineEncoder(Script):
            def encode_feedback(self, messages):
                raise ProviderError("encoder unavailable")

        provider = OfflineEncoder(BORE)
        session = self.session(provider, ahead=0)
        self.assertEqual(session.next(10)["status"], "provider_error")
        self.assertFalse(provider.requests)

    def test_late_opaque_code_is_discarded_after_designer_edit(self):
        entered, released = Event(), Event()

        class WaitingEncoder(Script):
            def encode_feedback(self, messages):
                turn = super().encode_feedback(messages)
                if len(self.encodings) == 1:
                    entered.set()
                    released.wait(10)
                    return ProviderTurn(None, "old-branch-only", {})
                return turn

        provider = WaitingEncoder({"kind": "ask", "question": "Which revised tooling?"})
        session = self.session(provider)
        try:
            self.assertTrue(entered.wait(10))
            session.edit({"context": "Revised tooling."})
        finally:
            released.set()
        self.assertEqual(session.next(12)["status"], "needs_designer")
        self.assertEqual(len(provider.requests), 1)
        self.assertNotIn("old-branch-only", json.dumps(provider.requests))

    def test_verified_source_passage(self):
        from passage_sources import ROOT, task_for
        from passage_environment import PassageEnvironment

        if not (ROOT / "data/ship-kcs/NAPA-OHCM_MID-SHIP-V286.zip").exists():
            self.skipTest("Optional publisher-supplied NAPA hull")
        context = task_for("napa", "window-1")
        env = PassageEnvironment("napa", context)
        node = env.initial
        role = env.observe(node)["routes"]["service_water"]
        route, od, host, allowance = (
            role["ref"],
            role["outer_diameter"],
            env.kernel.scene.host,
            env.kernel.scene.allowance_symbol,
        )
        actions = [
            {
                "kind": "passage",
                "tokens": ["OP.locate_crossing", route, host],
                "intent": {"route": route, "basis": context},
            },
            {"kind": "passage", "tokens": ["OP.derive_bore", "REL.sum", od, allowance]},
            {"kind": "passage", "tokens": ["OP.cut_passage", host, route]},
        ]
        for action in actions:
            node = env.apply(node, action)
            env.commit(node)
        proof = env.finish(node)
        self.assertEqual(len(proof["passed_interventions"]), 4)
        self.assertFalse(proof["material_at_route"][route])


if __name__ == "__main__":
    unittest.main()
