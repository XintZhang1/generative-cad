import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from cad_decision_loop import DecisionLoop
from cad_environment import CadEnvironment
from cad_sequence import DIALECT
from deepseek_api import ProviderError, ProviderTurn
from evidence import Evidence
from history import DesignError
from sequence_runtime import SequenceService, accept, accept_from_editor, predict


class Scripted:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.inputs = []

    def generate_turn(self, mode, messages):
        self.inputs.append(deepcopy(messages))
        action = next(self.actions)
        if isinstance(action, Exception):
            raise action
        return ProviderTurn(action, json.dumps(action), {})


def sleeve():
    doc = json.loads(Path("examples/flanged_sleeve.json").read_bytes())
    doc.update(result="plane", context="Drill the specified bicycle sleeve bore.")
    doc["history"] = doc["history"][:5]
    doc["quantities"] = {k: "length" for k in [*doc["bindings"], *doc["relations"]]}
    return doc


def bore(receiver="plane"):
    return {"kind": "cad", "step": ["bored", receiver, "hole", ["$bore"]]}


def setup(force):
    return {
        "normal_force_n": force,
        "allowable_traction_pa": 1.5e6,
        "load_face": ">Z",
        "support_face": "<Z",
        "required": True,
    }


class EnvironmentTests(unittest.TestCase):
    def test_static_native_inspection_and_causal_repair(self):
        doc = sleeve()
        provider = Scripted(
            bore("absent"),
            {"kind": "cad", "step": ["bad", "plane", "hole", [0.027]]},
            {"kind": "inspect", "target": "plane"},
            bore(),
            {"kind": "finish"},
        )
        journal = []
        loop = DecisionLoop(CadEnvironment(doc), provider, journal=journal.append)
        trial = loop.suggest()
        self.assertEqual(trial["status"], "verified")
        self.assertEqual(loop.current.document, doc)
        events = [
            json.loads(m["content"])
            for m in provider.inputs[-1][2:]
            if m["role"] == "user"
        ]
        self.assertEqual(len(events), 3)
        self.assertEqual(
            events[-1]["check"]["observation"]["receiver_type"], "Workplane"
        )
        for previous, current in zip(provider.inputs, provider.inputs[1:]):
            self.assertEqual(current[: len(previous)], previous)
        self.assertNotIn("0.02", json.dumps(provider.inputs[0]))
        self.assertEqual(
            trial["observed"]["symbols"]["bore"]["equation"]["args"], ["outside"]
        )
        volume = loop.current.execution.volume
        loop.accept(trial["ticket"])
        self.assertLess(loop.current.execution.volume, volume)
        self.assertEqual(loop.current.document["history"][2]["op"], "edit")
        done = loop.suggest()
        self.assertEqual(done["decision"]["kind"], "finish")
        self.assertEqual(
            json.loads(provider.inputs[-1][-1]["content"])["delta"]["set"]["active"],
            "bored",
        )
        self.assertFalse(loop.closed)
        loop.accept(done["ticket"])
        self.assertTrue(loop.closed)
        self.assertEqual([r["event"] for r in journal].count("feedback"), 3)
        requests = [r["request_delta"] for r in journal if r["event"] == "decision"]
        previous = []
        for index, patch in enumerate(requests):
            self.assertEqual(patch["keep"], len(previous))
            previous = previous[: patch["keep"]] + patch["append"]
            self.assertEqual(previous, provider.inputs[index])
        self.assertEqual(sum(len(p["append"]) for p in requests), len(previous))

    def test_revision_using_unbound_dimension_cannot_replace_working_geometry(self):
        doc = sleeve()
        doc["bindings"]["spare"] = None
        doc["quantities"]["spare"] = "length"
        loop = DecisionLoop(
            CadEnvironment(doc),
            Scripted(
                bore(), {"kind": "revise", "feature": "bored", "args": ["$spare"]}
            ),
            repair_rounds=1,
        )
        loop.accept(loop.suggest()["ticket"])
        before = loop.current
        failed = loop.suggest()
        self.assertEqual(failed["status"], "round_limit")
        self.assertEqual(failed["dialogue"][0]["response"]["symbols"], ["spare"])
        self.assertFalse(loop.tickets)
        self.assertIs(loop.current, before)

    def test_only_online_designer_authored_failures_enter_maintenance(self):
        from cad_sequence import ReplayError

        action = {"kind": "cad", "step": ["bad", "plane", "hole", []]}
        bad = sleeve()
        bad["history"].append({"id": "bad", "on": "plane", "op": "hole", "args": []})
        bad["result"] = "bad"
        with TemporaryDirectory() as temp:
            db = Evidence(
                state_dir=Path(temp), device="cad-environment", version="unversioned"
            )
            service = SequenceService(db, Scripted())
            env = service.environment(sleeve(), "assist")
            with self.assertRaises(ReplayError):
                env.apply(env.initial, action)
            with self.assertRaises(ReplayError):
                service.environment(bad, "local")
            with db.connection() as conn:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 0
                )
            with self.assertRaises(ReplayError):
                service.environment(bad, "assist")
            with db.connection() as conn:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 1
                )

    def test_explicit_stage_applies_to_saved_and_generated_plans(self):
        stage = {
            "id": "drill",
            "objective": "Drill",
            "allowed_ops": ["hole"],
            "exit": {"active_op": "hole"},
        }
        other = {**stage, "id": "inspect"}
        base = {**sleeve(), "process_planning": "auto"}

        class Planner:
            def generate(self, *args):
                return {
                    "process_stage": stage,
                    "relation_focus": {
                        "target_symbols": [],
                        "source_roles": [],
                        "operators": [],
                    },
                }

        with TemporaryDirectory() as temp:
            db = Evidence(
                state_dir=Path(temp) / "state",
                device="cad-environment",
                version="unversioned",
            )
            service = SequenceService(db, Planner())
            for doc in (base, {**base, "stage_plan": {"process_stage": stage}}):
                with self.assertRaisesRegex(DesignError, "explicitly requested stage"):
                    predict(doc, temp, service=service, stage=other)
                self.assertEqual(
                    service.environment(doc, "assist", stage=stage).initial.document[
                        "process_stage"
                    ],
                    stage,
                )

    def test_rejected_and_changed_geometry_invalidate_all_tickets(self):
        doc = sleeve()
        doc["cae_setup"] = setup(1000)
        loop = DecisionLoop(
            CadEnvironment(doc),
            Scripted(
                bore(),
                bore(),
                bore(),
                {"kind": "finish"},
                {"kind": "ask", "question": "Change load or geometry?"},
            ),
        )
        self.assertEqual(loop.current.cae["status"], "within_limit")
        old = loop.suggest()
        sibling = loop.suggest()
        loop.reject(old["ticket"], "Wait for the revised load case.")
        with self.assertRaisesRegex(DesignError, "Stale"):
            loop.accept(sibling["ticket"])
        trial = loop.suggest()
        rejection = json.loads(loop.provider.inputs[-1][-1]["content"])
        self.assertEqual(rejection["event"], "rejected")
        self.assertEqual(rejection["attempted"]["operation"], "hole")
        obs = loop.edit(
            {"bindings": {"outside": 0.01}, "cae_setup": setup(1000)},
            "Designer reduced external radius.",
        )
        self.assertEqual(obs["cae"]["status"], "over_limit")
        self.assertNotIn("measurements_si", obs["cae"])
        with self.assertRaisesRegex(DesignError, "Stale"):
            loop.accept(trial["ticket"])
        self.assertEqual(loop.suggest()["status"], "needs_designer")
        self.assertIn("over_limit", str(loop.provider.inputs[-1][-1]))
        self.assertEqual(loop.current.document["result"], "plane")

    def test_relation_recovers_an_unreplayable_prefix(self):
        doc = sleeve()
        doc["history"].append(
            {"id": "bored", "on": "plane", "op": "hole", "args": ["$bore"]}
        )
        doc["result"] = "bored"
        doc["bindings"]["bore"] = None
        del doc["relations"]["bore"]
        propose = {
            "kind": "relate",
            "symbol": "bore",
            "expression": ["half", "outside"],
        }
        loop = DecisionLoop(
            CadEnvironment(doc),
            Scripted({**propose, "expression": ["equal", "bore"]}, propose),
        )
        self.assertIsNone(loop.current.execution)
        trial = loop.suggest()
        loop.accept(trial["ticket"])
        self.assertGreater(loop.current.execution.volume, 0)
        self.assertEqual(loop.current.symbols["bore"]["state"], "resolved")
        self.assertEqual(loop.current.document["relations"]["bore"]["kind"], "half")
        self.assertNotIn("bore", loop.current.document["bindings"])
        detached = loop.env.apply(
            loop.current,
            {
                "kind": "cad",
                "step": ["unrelated", None, "Solid.makeSphere", ["$outside"]],
            },
        )
        with self.assertRaisesRegex(DesignError, "retain material"):
            loop.env.finish(detached)

    def test_saved_stage_constrains_a_prefix_after_its_symbol_is_resolved(self):
        doc = sleeve()
        doc["bindings"]["bore"] = None
        del doc["relations"]["bore"]
        doc["history"].append(
            {"id": "bored", "on": "plane", "op": "hole", "args": ["$bore"]}
        )
        stage = {
            "id": "round_edge",
            "objective": "Round the edge",
            "allowed_ops": ["fillet"],
            "exit": {"active_op": "fillet"},
        }
        doc.update(
            result="bored", process_planning="auto", stage_plan={"process_stage": stage}
        )
        with TemporaryDirectory() as temp:
            db = Evidence(
                state_dir=Path(temp), device="cad-environment", version="unversioned"
            )
            env = SequenceService(db, Scripted()).environment(doc, "local")
            self.assertIsNone(env.initial.execution)
            current = env.apply(
                env.initial,
                {"kind": "relate", "symbol": "bore", "expression": ["half", "outside"]},
            )
            with self.assertRaisesRegex(DesignError, "stage"):
                env.finish(current)

            class Planner:
                def generate(self, *args):
                    return {
                        "process_stage": stage,
                        "relation_focus": {
                            "target_symbols": [],
                            "source_roles": [],
                            "operators": [],
                        },
                    }

            del doc["stage_plan"]
            pending = SequenceService(db, Planner()).environment(doc, "assist")
            self.assertIsNone(pending.initial.execution)
            recovered = pending.apply(
                pending.initial,
                {"kind": "relate", "symbol": "bore", "expression": ["half", "outside"]},
            )
            self.assertEqual(recovered.document["process_stage"]["id"], stage["id"])
            self.assertEqual(
                recovered.execution.document["stage_plan"],
                recovered.document["stage_plan"],
            )
            with self.assertRaisesRegex(DesignError, "stage"):
                pending.finish(recovered)

    def test_process_finish_and_detached_intermediates(self):
        doc = sleeve()
        doc["process_stage"] = {
            "id": "bore_stage",
            "objective": "Make the bore",
            "allowed_ops": ["hole"],
            "exit": {"active_op": "hole", "kernel_all": ["BODY.ONE_SOLID"]},
        }
        loop = DecisionLoop(
            CadEnvironment(doc),
            Scripted({"kind": "finish"}, bore(), {"kind": "finish"}),
        )
        step = loop.suggest()
        self.assertEqual(
            json.loads(loop.provider.inputs[1][-1]["content"])["check"]["code"],
            "invalid_decision",
        )
        loop.accept(step["ticket"])
        self.assertTrue(loop.suggest()["observed"]["stage"]["complete"])
        env = CadEnvironment(sleeve())
        child = env.apply(
            env.initial,
            {"kind": "cad", "step": ["other", None, "Solid.makeSphere", ["$outside"]]},
        )
        with self.assertRaisesRegex(DesignError, "retain material"):
            env.finish(child)

    def test_no_candidate_on_provider_error_or_local_mode(self):
        provider = Scripted(ProviderError("offline"))
        env = CadEnvironment(sleeve())
        self.assertEqual(
            DecisionLoop(env, provider, mode="local").suggest()["status"], "observed"
        )
        live = DecisionLoop(env, provider)
        self.assertEqual(live.suggest()["status"], "provider_error")
        self.assertFalse(live.tickets)
        self.assertEqual(len(provider.inputs), 1)

    def test_user_edit_while_the_provider_is_in_flight(self):
        entered, proceed = Event(), Event()

        class Paused:
            def generate_turn(self, *args):
                entered.set()
                if not proceed.wait(10):
                    raise TimeoutError()
                return ProviderTurn(bore(), json.dumps(bore()), {})

        loop = DecisionLoop(CadEnvironment(sleeve()), Paused())
        with ThreadPoolExecutor(1) as pool:
            response = pool.submit(loop.suggest)
            self.assertTrue(entered.wait(5))
            loop.edit({"context": "Hold this sleeve for inspection."})
            proceed.set()
            self.assertEqual(response.result()["status"], "stale")
        self.assertFalse(loop.tickets)

    def test_mount_proposal_needs_solved_references_and_measured_travel(self):
        doc = json.loads(Path("examples/bicycle_mount.json").read_bytes())
        env = CadEnvironment(doc)
        state = env.initial
        self.assertEqual(state.assembly["status"], "unresolved")
        for row in [
            ["points", "layout", "pushPoints", [doc["mount"]["points"]]],
            ["slot", "points", "slot2D", ["$slot_length", "$diameter"]],
            ["cut", "slot", "cutThruAll", []],
        ]:
            state = env.apply(state, {"kind": "cad", "step": row})
        self.assertEqual(state.assembly["pose_dof"], 1)
        self.assertTrue(state.assembly["required_travel_met"])
        self.assertNotIn("constraints", env.observe(state)["assembly"])
        with self.assertRaises(DesignError):
            env.apply(state, {"kind": "mate", "constraints": []})
        rows = list(reversed(state.assembly["constraints"]))
        mated = env.apply(state, {"kind": "mate", "constraints": rows})
        self.assertEqual(env.finish(mated)["assembly"]["status"], "verified")

    def test_active_batch_and_adoption_share_the_verified_document(self):
        with TemporaryDirectory() as tmp:
            db = Evidence(
                state_dir=Path(tmp) / "state",
                device="cad-environment",
                version="unversioned",
            )
            service = SequenceService(db, Scripted(bore(), {"kind": "finish"}))
            result = predict(sleeve(), tmp, service=service, horizon=1)
            self.assertEqual(
                (result["stop"], result["executed_actions"]), ("model_finish", 1)
            )
            folder = Path(result["directory"])
            original = json.loads((folder / "authored.json").read_bytes())
            candidate = result["recommendations"][0]["candidate"]
            self.assertEqual(accept(original, candidate), result["document"])
            self.assertEqual(
                accept_from_editor(sleeve(), original, candidate), result["document"]
            )
            with self.assertRaisesRegex(DesignError, "editor has changed"):
                accept_from_editor(
                    {**sleeve(), "context": "New working order."}, original, candidate
                )
            with self.assertRaisesRegex(DesignError, "revision"):
                accept({**original, "context": "Another brief"}, candidate)
            self.assertTrue((folder / "predicted.step").exists())
            self.assertTrue((folder / "interaction.jsonl").exists())
            self.assertEqual(original["dialect"], DIALECT)
            extra = SequenceService(
                db,
                Scripted(
                    bore(), {"kind": "cad", "step": ["more", "bored", "faces", [">Z"]]}
                ),
            )
            capped = predict(sleeve(), tmp, service=extra, horizon=1)
            self.assertEqual(
                (capped["stop"], capped["executed_actions"]), ("user_limit", 1)
            )
            self.assertEqual(capped["document"]["result"], "bored")
