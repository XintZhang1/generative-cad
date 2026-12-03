import unittest
import tempfile

import cadquery as cq
from cad_sequence import DIALECT, replay, symbolic_view
from kernel_tokens import tangent_state
from sequence_corpus import parse_program


def two_blocks(offset):
    return {
        "dialect": DIALECT,
        "units": "m",
        "bindings": {"size": 0.02, "offset": offset, "zero": 0},
        "quantities": {"size": "length", "offset": "length", "zero": "length"},
        "history": [
            {"id": "wp", "op": "Workplane"},
            {"id": "a", "on": "wp", "op": "box", "args": ["$size", "$size", "$size"]},
            {"id": "b", "on": "wp", "op": "box", "args": ["$size", "$size", "$size"]},
            {
                "id": "located",
                "on": "b",
                "op": "translate",
                "args": [["$offset", "$zero", "$zero"]],
            },
            {"id": "part", "on": "a", "op": "union", "args": ["@located"]},
        ],
    }


class KernelStateTests(unittest.TestCase):
    def test_audit_groups_parts_and_detects_a_missing_frozen_prefix(self):
        import json
        from pathlib import Path
        from kernel_tokens import contract_hash
        from recommendation_audit import ROOT, audit
        from sequence_model import encode
        from state_training import jobs

        cases = [
            {"signature": key, "split": "test", "document": parse_program(source)}
            for key, source in (
                ("block", "import cadquery as cq\nresult=cq.Workplane().box(4,3,2)"),
                ("ball", "import cadquery as cq\nresult=cq.Workplane().sphere(4)"),
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus, states = Path(tmp) / "corpus", Path(tmp) / "prefixes"
            corpus.write_text("\n".join(map(json.dumps, cases)), encoding="utf8")
            records = []
            for row in jobs(corpus, {"train": 0, "val": 0, "test": 2}):
                active = replay(row["doc"])
                records.append(
                    json.dumps(
                        {
                            "id": row["id"],
                            "split": "test",
                            "label": row["label"],
                            "contract": contract_hash(),
                            "state": active.kernel_tokens,
                            "prefix": encode(symbolic_view(active.document)),
                        }
                    )
                )
            states.write_text("\n".join(records), encoding="utf8")
            report = audit(corpus, states, ROOT / "models", test_parts=2)
            self.assertEqual(
                (report["test_parts"], report["test_prefixes"]), (2, len(records))
            )
            states.write_text("\n".join(records[1:]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Missing 1 frozen"):
                audit(corpus, states, ROOT / "models", test_parts=2)

    def test_source_scoped_hole_survives_a_height_crossing(self):
        from recommendation_audit import support_intent_check

        runs = support_intent_check()["results"]
        self.assertEqual(
            runs["global_highest"]["all_edits_pass"],
            {"keep_left": False, "follow_highest": True},
        )
        self.assertEqual(
            runs["source_scoped"]["all_edits_pass"],
            {"keep_left": True, "follow_highest": False},
        )
        for run in runs.values():
            self.assertTrue(all(edit["valid_brep"] for edit in run["edits"]))
            self.assertTrue(all(run["edits"][0]["intent_pass"].values()))

    def test_ranked_finish_beats_a_lower_valid_edit(self):
        from evidence import Evidence
        from sequence_model import STOP
        from legacy_sequence_runtime import SequenceService, checked_rollout

        class RankedPolicy:
            def options(self, current):
                receiver = current.document["history"][-1]["id"]

                def bound(op, args, p):
                    return (
                        op,
                        p,
                        {
                            "event": {
                                "id": "trial_" + op,
                                "op": op,
                                "on": receiver,
                                "args": args,
                            },
                            "relations": {},
                            "bindings": {},
                        },
                    )

                return [
                    bound("fillet", [1000], 0.6),
                    (STOP, 0.3, None),
                    bound("faces", [">Z"], 0.1),
                ]

        current = replay(
            parse_program("import cadquery as cq\nresult=cq.Workplane().box(12,10,8)")
        )
        with tempfile.TemporaryDirectory() as tmp:
            service = SequenceService(
                evidence=Evidence(state_dir=tmp), policy=RankedPolicy()
            )
            verified, chosen, _, trace, stop = checked_rollout(
                service, current, "local", 2
            )
            with service.evidence.connection() as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 0)
        self.assertEqual((stop, chosen), ("finish", []))
        self.assertIs(verified, current)
        self.assertTrue(trace[0]["rejected"])

    def test_failure_rewinds_only_the_predicted_suffix(self):
        from evidence import Evidence
        from sequence_model import STOP
        from legacy_sequence_runtime import SequenceService, checked_rollout
        from quality_oracle import equivalent

        class OriginalService:
            def recommend(self, current, mode, *, verified, rejected):
                return [{"op": STOP, "status": "finish"}]

        class RequiresPolicy(OriginalService):
            def recommend(self, current, mode, *, verified, rejected, record_failures):
                self.policy = record_failures
                return super().recommend(
                    current, mode, verified=verified, rejected=rejected
                )

        class LegacyForward:
            def __init__(self, service):
                self.service = service

            def recommend(self, *args, **kwargs):
                return self.service.recommend(*args, **kwargs)

        class Forward(LegacyForward):
            def __init__(self, service):
                super().__init__(service)
                self.__wrapped__ = service

        class PrivatePolicy:
            def __init__(self, service):
                self.service = service

            def recommend(self, *args, **kwargs):
                return self.service.recommend(*args, record_failures=False, **kwargs)

        class FixturePolicy:
            def options(self, current):
                last = current.document["history"][-1]

                def choice(op, args, p):
                    event = {
                        "id": "chosen_" + op,
                        "on": last["id"],
                        "op": op,
                        "args": args,
                    }
                    return op, p, {"event": event, "bindings": {}, "relations": {}}

                result = (
                    [choice("edges", ["|Z"], 0.55), choice("faces", [">Z"], 0.4)]
                    if last["op"] == "box"
                    else [choice("workplane", [], 0.95)]
                )
                return [*result, (STOP, 0.05, None)]

        initial = replay(
            parse_program("import cadquery as cq\nresult=cq.Workplane().box(12,10,8)")
        )
        for mode in ("local", "assist"):
            self.assertEqual(
                checked_rollout(OriginalService(), initial, mode, 2)[-1], "finish"
            )
            self.assertEqual(
                checked_rollout(Forward(OriginalService()), initial, mode, 2)[-1],
                "finish",
            )
            explicit = RequiresPolicy()
            self.assertEqual(checked_rollout(explicit, initial, mode, 2)[-1], "finish")
            self.assertEqual(explicit.policy, mode != "local")
            wrapped = RequiresPolicy()
            self.assertEqual(
                checked_rollout(Forward(wrapped), initial, mode, 2)[-1], "finish"
            )
            self.assertEqual(wrapped.policy, mode != "local")
            legacy_wrapper = LegacyForward(RequiresPolicy())
            self.assertEqual(
                checked_rollout(
                    legacy_wrapper,
                    initial,
                    mode,
                    2,
                    evidence_target=legacy_wrapper.service,
                )[-1],
                "finish",
            )
            self.assertEqual(legacy_wrapper.service.policy, mode != "local")
            private = RequiresPolicy()
            self.assertEqual(
                checked_rollout(PrivatePolicy(private), initial, mode, 2)[-1], "finish"
            )
            self.assertFalse(private.policy)
        with tempfile.TemporaryDirectory() as tmp:
            svc = SequenceService(
                evidence=Evidence(state_dir=tmp), policy=FixturePolicy()
            )
            out, sequence, _, trace, reason = checked_rollout(svc, initial, "local", 2)

        class FirstChoice:
            def __init__(self):
                self.calls = 0

            def generate(self, *args):
                self.calls += 1
                return {"choice": "C0", "relations": {}}

        with tempfile.TemporaryDirectory() as tmp:
            teacher = FirstChoice()
            svc = SequenceService(
                evidence=Evidence(state_dir=tmp, version="unversioned"),
                policy=FixturePolicy(),
                provider=teacher,
            )
            _, _, _, assisted_trace, _ = checked_rollout(
                Forward(svc), initial, "assist", 2
            )
            suffix_failures = [
                failure
                for row in assisted_trace
                if row.get("depth", 0) > 0
                for failure in row.get("rejected", [])
            ]
            self.assertTrue(suffix_failures)
            self.assertTrue(all(item["case"] for item in suffix_failures))
            self.assertEqual(teacher.calls, 1)
        self.assertEqual(reason, "horizon")
        self.assertEqual([s["op"] for s in sequence], ["faces", "workplane"])
        self.assertTrue(any(t.get("resume_depth") == 0 for t in trace))
        self.assertEqual(trace[0]["rejected"][0]["candidate"], "workplane")
        self.assertEqual(initial.document["history"][-1]["op"], "box")
        following = {
            "op": "hole",
            "on": sequence[-1]["candidate"]["event"]["id"],
            "id": "hole",
            "args": [2],
        }
        drilled = replay(
            {
                **out.document,
                "history": [*out.document["history"], following],
                "result": "hole",
            }
        )
        independently = (
            cq.Workplane().box(12, 10, 8).faces(">Z").workplane().hole(2).val()
        )
        self.assertTrue(equivalent(drilled.construction_shape, independently.wrapped))

    def test_same_history_distinct_kernel_state(self):
        joined, split, near = [replay(two_blocks(x)) for x in (0.01, 0.03, 0.020005)]
        self.assertEqual(symbolic_view(joined.document), symbolic_view(split.document))
        self.assertIn("BODY.ONE_SOLID", joined.kernel_tokens)
        self.assertIn("BODY.MULTIPLE_SOLIDS", split.kernel_tokens)
        self.assertIn("CONTACT.BODY_PAIR.BOX_GAP_ABOVE_FLOOR", split.kernel_tokens)
        self.assertIn("CONTACT.BODY_PAIR.GAP_WITHIN_FLOOR", near.kernel_tokens)
        scaled = two_blocks(0.03)
        scaled["units"] = "mm"
        scaled["bindings"] = {k: v * 1000 for k, v in scaled["bindings"].items()}
        self.assertEqual(split.kernel_tokens, replay(scaled).kernel_tokens)
        self.assertNotIn("offset", " ".join(split.kernel_tokens))

    def test_trace_and_constraint_sources(self):
        doc = {
            "dialect": DIALECT,
            "history": [
                {"id": "block", "op": "Solid.makeBox", "args": [10, 10, 10]},
                {"id": "tool", "op": "Solid.makeCylinder", "args": [2, 20]},
                {"id": "result", "op": "cut", "on": "block", "args": ["@tool"]},
            ],
        }
        e = replay(doc)
        self.assertIn("TRACE.BASE.FACE.MODIFIED.FACE", e.kernel_tokens)
        self.assertIn("TRACE.TOOL.FACE.DELETED", e.kernel_tokens)
        sketch = "import cadquery as cq\ns=cq.Sketch().segment((0,0),(5,0),tag='my_dimension').constrain('my_dimension','Length',5)"
        before = replay(parse_program(sketch + "\nresult=s"))
        after = replay(parse_program(sketch + "\nresult=s.solve()"))
        self.assertIn("CONSTRAINT.SKETCH.Length.G0", before.kernel_tokens)
        self.assertTrue(
            any(
                t.startswith("CONSTRAINT.BINDS.Length.G0.S")
                for t in before.kernel_tokens
            )
        )
        self.assertIn("SOLVER.CADQUERY.UNSOLVED", before.kernel_tokens)
        self.assertNotIn("SOLVER.CADQUERY.UNSOLVED", after.kernel_tokens)
        self.assertIn("SOLVER.RESIDUAL_UNKNOWN", after.kernel_tokens)
        self.assertNotIn("my_dimension", " ".join(after.kernel_tokens))

    def test_shallow_crease_and_risky_index(self):
        def crease(z):
            body = (
                cq.Workplane("XZ")
                .polyline([(-30, 0), (0, 0), (30, z), (30, -20), (-30, -20)])
                .close()
                .extrude(30)
            )
            edge = min(
                body.edges("|Y").vals(),
                key=lambda e: abs(e.Center().x) + abs(e.Center().z),
            )
            faces = [
                f.wrapped
                for f in body.val().Faces()
                if any(t.wrapped.IsSame(edge.wrapped) for t in f.Edges())
            ]
            return tangent_state(edge.wrapped, faces)

        self.assertEqual(crease(0.001), "PLANAR_NEAR")
        self.assertEqual(crease(2), "PLANAR_TRANSVERSE")
        doc = parse_program(
            "import cadquery as cq\nresult=cq.Workplane().box(5,4,3).faces().first()"
        )
        self.assertIn("TRACE.POSITIONAL_FROM_MULTIPLE", replay(doc).kernel_tokens)
