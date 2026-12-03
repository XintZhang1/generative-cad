from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import cadquery as cq
from cad_sequence import (
    CATALOG,
    DIALECT,
    ReplayError,
    replay,
    symbolic_view,
)
from cad_studio import EXAMPLE, load_bytes
from deepseek_api import DeepSeek, ProviderError
from evidence import Evidence, ROOT
from kernel import difference
from quality_gate import evaluate
from quality_lint import issues
from sequence_corpus import parse_program
from legacy_sequence_runtime import SequenceService


class SequenceTests(unittest.TestCase):
    def test_review_lint_preserves_unicode_paths_and_existing_statements(self):
        from quality_lint import learn

        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)

            def git(*args):
                return subprocess.check_output(
                    [
                        "git",
                        "-C",
                        tmp,
                        "-c",
                        "user.name=CAD test",
                        "-c",
                        "user.email=cad@example.invalid",
                        "-c",
                        "core.quotepath=true",
                        *args,
                    ],
                    encoding="utf8",
                ).strip()

            git("init", "-q")
            edited, added = "part_零件.py", "mesh_曲面.py"
            (tree / edited).write_text("existing()\n", encoding="utf8")
            git("add", "--", edited)
            git("commit", "-qm", "baseline")
            base = git("rev-parse", "HEAD")
            (tree / edited).write_text("existing()\nnew_call()\n", encoding="utf8")
            (tree / added).write_text("other_call()\n", encoding="utf8")
            git("add", "--", edited, added)
            git("commit", "-qm", "candidate")
            findings = [f"{edited}:1 prior", f"{edited}:2 new", f"{added}:1 added"]
            rules = learn(
                tree, base, git("rev-parse", "HEAD"), findings, {edited, added}
            )
            self.assertEqual([r["reason"] for r in rules], findings[1:])

    def test_worker_scope_closes_descendants_after_exit_or_timeout(self):
        import socket
        import sys
        from time import monotonic, sleep
        from isolated_gate import running_worker

        child = """
import socket, sys
from pathlib import Path
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(30)
    target = Path(sys.argv[1])
    temp = target.with_suffix(".tmp")
    temp.write_text(str(listener.getsockname()[1]), encoding="ascii")
    temp.replace(target)
    while True:
        conn, _ = listener.accept()
        conn.close()
"""
        parent = """
import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
if sys.argv[3] == "wait":
    sys.exit(child.wait())
"""
        for action in ("wait", "exit"):
            with self.subTest(leader=action), tempfile.TemporaryDirectory() as tmp:
                marker = Path(tmp) / "port"
                with running_worker(
                    [sys.executable, "-c", parent, child, str(marker), action]
                ) as process:
                    deadline = monotonic() + 15
                    while not marker.exists() and monotonic() < deadline:
                        sleep(0.02)
                    self.assertTrue(
                        marker.is_file(), "Descendant listener failed to start"
                    )
                    address = ("127.0.0.1", int(marker.read_text(encoding="ascii")))
                    with socket.create_connection(address, timeout=2):
                        pass
                    if action == "exit":
                        self.assertEqual(process.wait(timeout=10), 0)
                self.assertIsNotNone(process.returncode)
                deadline = monotonic() + 8
                while monotonic() < deadline:
                    try:
                        with socket.create_connection(address, timeout=3):
                            pass
                    except ConnectionRefusedError:
                        break
                    except TimeoutError:
                        continue
                    sleep(0.02)
                else:
                    self.fail("Descendant listener survived the worker scope")

    def test_import_display_selection_and_untracked_revision(self):
        doc = parse_program(
            "import cadquery as cq\nfirst=cq.Workplane().box(2,3,4)\nshow_object(first)\nother=cq.Workplane().sphere(9)"
        )
        self.assertAlmostEqual(replay(doc).volume, 24.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "-C", tmp, "init", "-q"], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    tmp,
                    "-c",
                    "user.name=CAD",
                    "-c",
                    "user.email=cad@example.invalid",
                    "commit",
                    "-q",
                    "--allow-empty",
                    "-m",
                    "first",
                ],
                check=True,
            )
            adapter = root / "尺寸 换算.py"
            adapter.write_text("def f(): return 4", encoding="utf8")
            first = Evidence(root).version
            self.assertTrue(first.startswith("working-"))
            adapter.write_text("def f(): return 5", encoding="utf8")
            self.assertNotEqual(Evidence(root).version, first)

    def test_edit_order_focus_and_runtime_symbols(self):
        from sequence_model import encode, instantiate
        from cad_sequence import canonical
        from quality_oracle import solid_equal

        tape = {
            "dialect": DIALECT,
            "history": [
                {"op": "Workplane", "id": "w"},
                {"op": "box", "id": "b", "on": "w", "args": [0, 2, 3]},
                {"op": "edit", "target": "b", "args": [1, 2, 3]},
            ],
        }
        with self.assertRaises(ReplayError) as bad:
            replay(tape)
        self.assertEqual((bad.exception.index, bad.exception.op), (1, "box"))
        tape["history"][1]["args"] = [1, 2, 3]
        tape["history"][2]["args"] = [0, 2, 3]
        with self.assertRaises(ReplayError) as edit:
            replay(tape)
        self.assertEqual((edit.exception.index, edit.exception.op), (2, "edit"))
        doc = canonical({**tape, "history": tape["history"][:2]})
        self.assertNotEqual(
            encode(symbolic_view(doc)), encode(symbolic_view({**doc, "result": "w"}))
        )
        template = {"args": ["$S0"], "kwargs": {}, "symbols": {"S0": {}}}
        event = instantiate(doc, "Solid.makeSphere", None, template)
        self.assertTrue(event["event"]["id"].isidentifier())
        self.assertTrue(all(n.isidentifier() for n in event["bindings"]))
        a = cq.Solid.makeBox(4, 4, 4)
        self.assertFalse(solid_equal(a.wrapped, a.translate((1, 0, 0)).wrapped))
        rules = json.loads(
            (ROOT / "quality/experience.json").read_text(encoding="utf8")
        )
        self.assertTrue(
            issues("import kernel as k\nk.registry.update({})", "source.py", rules)
        )
        self.assertFalse(
            issues("def f():\n    local={}\n    local.update(a=1)", "source.py", rules)
        )

    def test_native_catalog_contract(self):
        for cls, ops in CATALOG.items():
            for op in ops:
                if cls == "topology":
                    from local_topology import local_tolerance

                    target = local_tolerance
                elif cls == "construct":
                    owner, _, member = op.partition(".")
                    target = getattr(cq, owner)
                    if member:
                        target = getattr(target, member)
                else:
                    target = getattr(getattr(cq, cls), op)
                self.assertTrue(callable(target), (cls, op))

    def test_dirty_recheck_keeps_failure_and_records_recoverable_error(self):
        from maintenance import reconcile

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            root = home / "repo"
            root.mkdir()

            def git(*args):
                return subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(root),
                        "-c",
                        "user.name=CAD",
                        "-c",
                        "user.email=cad@example.invalid",
                        *args,
                    ],
                    text=True,
                ).strip()

            git("init", "-q")
            git("commit", "-q", "--allow-empty", "-m", "before")
            old = git("rev-parse", "HEAD")
            opts = {
                "state_dir": home / "state",
                "model_dir": home / "custom-models",
                "device": "cpu",
            }
            before = Evidence(root, version=old, **opts)
            doc = {
                "dialect": DIALECT,
                "history": [{"id": "p", "op": "Vertex.makeVertex"}],
                "reference": {"vertex_m": [0, 0, 0]},
            }
            key = before.record(
                doc,
                ReplayError("unsupported_command", 0, "Vertex.makeVertex", "missing"),
            )
            git("commit", "-q", "--allow-empty", "-m", "after")
            head = git("rev-parse", "HEAD")
            after = Evidence(root, version=head, **opts)
            tree = after.home / "baselines" / after.runtime / old
            tree.parent.mkdir(parents=True)
            git("worktree", "add", "-q", "--detach", str(tree), old)
            (tree / "edited.py").write_text("value = 1", encoding="utf8")
            reconcile(after)
            with after.connection() as c:
                self.assertEqual(
                    c.execute(
                        "SELECT outcome FROM rechecks WHERE id=? AND revision=?",
                        (key, head),
                    ).fetchone()[0],
                    "needs_attention",
                )
                self.assertEqual(
                    c.execute(
                        "SELECT count(*) FROM lessons WHERE rule='version-recheck'"
                    ).fetchone()[0],
                    1,
                )
            self.assertEqual(before.factors(), after.factors())

    def test_frozen_holdout_requires_every_reference(self):
        from hashlib import sha256
        from quality_gate import check_holdout

        fixture = {
            "corpus_sha256": "corpus",
            "test_ids_sha256": sha256(b"a\nb").hexdigest(),
            "expected_failures": {"b": ["operation_failed", 2, "chamfer"]},
        }
        good = {"id": "a", "status": ["ok"], "equivalent": True}
        known = {"id": "b", "status": ["operation_failed", 2, "chamfer"]}
        self.assertEqual(check_holdout([good, known], fixture, "corpus"), (True, []))
        self.assertEqual(check_holdout([good], fixture, "corpus"), (False, []))
        self.assertEqual(
            check_holdout([good, {**known, "status": ["timeout"]}], fixture, "corpus"),
            (True, ["b"]),
        )
        self.assertEqual(
            check_holdout([{**good, "equivalent": False}, known], fixture, "corpus"),
            (True, ["a"]),
        )

    def test_scale_equivalence(self):
        for length in (0.012, 0.12, 1.2):
            base = cq.Workplane().box(length, length, length).val()
            offset = base.translate((3 * length, 0, 0))
            self.assertFalse(difference(base.wrapped, offset.wrapped)["equivalent"])
            self.assertTrue(difference(base.wrapped, base.wrapped)["equivalent"])
        cube = cq.Workplane().box(1, 1, 1)
        bore = cube.faces(">Z").workplane().hole(0.01)
        self.assertFalse(
            difference(cube.val().wrapped, bore.val().wrapped)["equivalent"]
        )

    def test_modeling_families(self):
        samples = [
            ("cq.Workplane('XY').rect(6,4).extrude(3)", 72),
            ("cq.Workplane('XZ').moveTo(4,0).rect(2,3).revolve()", 48 * math.pi),
            (
                "cq.Workplane('XY').circle(3).workplane(offset=6).circle(2).loft()",
                38 * math.pi,
            ),
            ("cq.Workplane('XY').box(8,8,8).edges('|Z').fillet(1)", None),
            ("cq.Workplane('XY').box(8,8,8).edges('|Z').chamfer(1)", None),
            ("cq.Workplane('XY').box(8,8,8).faces('>Z').shell(-1)", None),
            (
                "cq.Workplane('XY').circle(2).sweep(cq.Workplane('XZ').lineTo(0,6))",
                24 * math.pi,
            ),
            (
                "cq.Workplane('XY').box(6,6,6).cut(cq.Workplane('XY').sphere(2))",
                216 - 32 * math.pi / 3,
            ),
            (
                "cq.Workplane('XY').box(6,6,6).intersect(cq.Workplane('XY').sphere(2))",
                32 * math.pi / 3,
            ),
            (
                "cq.Workplane('XY').box(4,4,4).union(cq.Workplane('XY').box(4,4,4).translate((2,0,0)))",
                96,
            ),
            ("cq.Workplane('XY').sketch().rect(6,4).finalize().extrude(3)", 72),
            (
                "cq.Workplane('XY').box(6,6,6).rotate((0,0,0),(0,0,1),45).mirror('XY')",
                216,
            ),
        ]
        for expr, expected in samples:
            with self.subTest(expr=expr):
                result = replay(parse_program("import cadquery as cq\nresult=" + expr))
                self.assertGreater(result.volume, 0)
                if expected is not None:
                    self.assertAlmostEqual(expected, result.volume, places=5)
        torus = replay(
            {
                "dialect": DIALECT,
                "history": [{"op": "Solid.makeTorus", "id": "t", "args": [8, 2]}],
            }
        )
        self.assertAlmostEqual(torus.volume, 64 * math.pi**2, places=5)

    def test_archive_and_failure_barrier(self):
        raw = b' {"dialect":"vendor.unknown","history":[{"op":"custom","parameter":6}]} \r\n'
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            doc = load_bytes(raw, ".json", home)
            self.assertEqual(next((home / "originals").iterdir()).read_bytes(), raw)
            with self.assertRaisesRegex(ReplayError, "unsupported_dialect"):
                replay(doc)
        doc = {
            "dialect": DIALECT,
            "history": [
                {"id": "wp", "op": "Workplane"},
                {"id": "x", "on": "wp", "op": "newVendorFillet"},
                {"id": "body", "on": "wp", "op": "box", "args": [3, 4, 5]},
            ],
        }
        with self.assertRaises(ReplayError) as e:
            replay(doc)
        self.assertEqual((e.exception.index, e.exception.op), (1, "newVendorFillet"))

    def test_symbolic_prediction_and_current_body(self):
        doc = json.loads(EXAMPLE.read_text(encoding="utf8"))
        current = replay(doc)
        changed = deepcopy(doc)
        changed["bindings"] = {k: 2 * v for k, v in doc["bindings"].items()}
        large = replay(changed)
        self.assertEqual(symbolic_view(current.document), symbolic_view(large.document))
        self.assertAlmostEqual(large.volume, 8 * current.volume, places=6)
        self.assertEqual(len(current.document["history"]), len(doc["history"]) - 1)
        with_selection = deepcopy(current.document)
        with_selection["history"].append(
            {"id": "faces", "on": "part", "op": "faces", "args": [">Z"]}
        )
        self.assertAlmostEqual(replay(with_selection).volume, current.volume)
        with tempfile.TemporaryDirectory() as tmp:
            svc = SequenceService(evidence=Evidence(state_dir=tmp))
            options = svc.recommend(current)
            self.assertTrue(options)
            self.assertTrue(
                all(
                    x["status"] in ("executed", "needs_binding", "finish")
                    for x in options
                )
            )

    def test_versioned_modelability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", tmp, *args], text=True
                ).strip()

            git("init", "-q")

            def commit(msg):
                git(
                    "-c",
                    "user.email=cad@example.invalid",
                    "-c",
                    "user.name=CAD",
                    "commit",
                    "-q",
                    "--allow-empty",
                    "-m",
                    msg,
                )
                return git("rev-parse", "HEAD")

            one = commit("first")
            db = Evidence(root, version=one)
            doc = {
                "dialect": DIALECT,
                "history": [
                    {"id": "a", "op": "Workplane"},
                    {"id": "x", "on": "a", "op": "fillet"},
                ],
            }
            err = ReplayError("operation_failed", 1, "fillet", "radius out of range")
            key = db.record(doc, err)
            db.record(doc, err)
            two = commit("candidate")
            self.assertEqual(
                Evidence(root, version=two).factors(),
                {DIALECT + ":Workplane/fillet": 0.5},
            )
            with db.connection() as c:
                c.execute(
                    "INSERT INTO observations(id,revision,outcome) VALUES(?,?,'fixed')",
                    (key, two),
                )
                self.assertEqual(
                    c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 1
                )
            self.assertFalse(Evidence(root, version=two).factors())
            self.assertTrue(db.factors())

    def test_exact_provider_route_and_lint(self):
        class BadProvider(DeepSeek):
            def request(self, *args, **kwargs):
                return {"data": [{"id": "deepseek-flash", "name": "Other"}]}

        with self.assertRaises(ProviderError):
            BadProvider().verify()
        rules = json.loads(
            (ROOT / "quality/experience.json").read_text(encoding="utf8")
        )
        self.assertTrue(
            issues("import math as m\nm.sqrt = lambda x: x", "source.py", rules)
        )
        self.assertTrue(
            issues(
                "from unittest.mock import patch as p\np('kernel.volume')",
                "source.py",
                rules,
            )
        )
        self.assertFalse(
            issues("def apply(shape):\n    return shape.Volume()", "source.py", rules)
        )
        base = {
            "id": "a",
            "status": ["ok"],
            "topology": [1],
            "volume": 1,
            "area": 1,
            "ms": 1,
            "family": "cut",
        }
        bad, _ = evaluate(
            [base, {**base, "id": "b"}],
            [{**base, "status": ["error"]}, {**base, "id": "b", "equivalent": True}],
        )
        self.assertEqual(bad, ["a"])


if __name__ == "__main__":
    unittest.main()
