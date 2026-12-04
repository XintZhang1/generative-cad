import json
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy

from intranet.compiler import GEOMETRY_M, Rejection
from intranet.constraint_graph import PointGraph
from intranet.providers import SolverRegistry
from intranet.session import EngineeringSession
from intranet.sggcs import SGGCS, SGGCSWorker, license_status
from workbench.desktop_state import Workbench
from test_intranet import JOB, BOX, RecordedGeometry, Turns


class FixtureWorker:
    """Deterministic coordinate readbacks for the signed-offset capability fixtures."""

    def __init__(self):
        self.version = "fixture-1"
        self.disabled = {}
        self.axes = [2, 3]
        self.probes = 0

    def runtime_id(self):
        return "fixture/" + self.version

    def license(self, d):
        return self.disabled.get(d, {})

    def call(self, action, payload=None):
        if action in ("contract", "describe"):
            self.probes += 1
            return dict(
                protocol=1,
                headers_sha256="0" * 64,
                sdk_version=self.version,
                dimensions=self.axes,
                equations=["coincident", "distance", "projection"],
            )
        # These test work orders each use one driving fixed reference or a signed projection.
        fixed_driving = next(
            (
                v
                for point in payload["points"]
                if point["fixed"]
                for v in point["at"]
                if abs(v) > 0.002
            ),
            0.027,
        )
        driving = next(
            (e["value"] for e in payload["equations"] if e.get("value", 0) != 0),
            fixed_driving,
        )
        coords = [
            p["at"] if p["fixed"] else [driving if v != 0 else 0.0 for v in p["at"]]
            for p in payload["points"]
        ]
        return {"status": "solved", "points": coords}


def adapter():
    worker = FixtureWorker()
    s = SGGCS(".", worker=worker)
    r = SolverRegistry()
    r.register(s)
    return worker, r


class CheckedGeometry(RecordedGeometry):
    def check_interface(self):
        return {
            "id": "fixture",
            "version": "runtime-3",
            "operations": ["box"],
            "checks": ["volume_m3"],
        }


class SggcsContractTests(unittest.TestCase):
    def test_missing_files_are_a_local_observation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            w = SGGCSWorker(path)
            self.assertEqual(SGGCS(path).refresh()["code"], "SOLVER_BRIDGE_MISSING")
            self.assertFalse((path / "SGGCS_API.dll").exists())
            with self.assertRaisesRegex(Rejection, "SOLVER_BRIDGE_MISSING"):
                w.call("contract")
            self.assertEqual(
                license_status(path / "missing.lic")["code"], "SOLVER_LICENSE_MISSING"
            )
            lic = path / "synthetic.lic"
            lic.write_text("valid-to = 2001-01-01\n")
            self.assertEqual(
                license_status(lic),
                {"code": "SOLVER_LICENSE_EXPIRED", "valid_to": "2001-01-01"},
            )
            lic.write_text("server-managed entitlement")
            self.assertEqual(license_status(lic), {})

    def test_capabilities_are_dimension_specific_and_refreshable(self):
        w, r = adapter()
        info = r.describe()
        self.assertNotIn("offset_z", info["dimensions"]["2"]["constraints"])
        self.assertIn("offset_z", info["dimensions"]["3"]["constraints"])
        w.disabled = {2: {"code": "SOLVER_LICENSE_EXPIRED", "valid_to": "2001-01-01"}}
        self.assertEqual(r.refresh()["dimensions"]["2"]["constraints"], [])
        result = r.solve(
            ["copy_w"], [{"kind": "equal_length", "known": "w"}], {"w": 0.035}
        )
        self.assertAlmostEqual(result["values_m"]["copy_w"], 0.035)
        w.axes = [2]
        info = r.refresh()
        self.assertEqual(info["status"], "unavailable")
        self.assertEqual(info["constraints"], [])
        with self.assertRaisesRegex(Rejection, "SOLVER_DIMENSIONS_UNAVAILABLE"):
            r.solve(["u"], [{"kind": "equal_length", "known": "w"}], {"w": 0.035})

    def test_joint_symbolic_coordinates_residuals_and_rank(self):
        req = {
            "unknowns": ["x", "y"],
            "known_m": {"o": 0.0, "dx": 0.03, "dy": 0.04, "r": 0.05},
            "tolerance_m": GEOMETRY_M,
        }
        a = ["$o", "$o"]
        b = ["$x", "$y"]
        eq = lambda k, v: {"kind": k, "a": a, "b": b, "value": v}
        graph = PointGraph(
            dict(req, constraints=[eq("offset_x", "$dx"), eq("distance", "$r")])
        )
        actual = {"status": "solved", "points": [[0.0, 0.0], [0.03, 0.04]]}
        self.assertEqual(graph.certify(actual)["values_m"], {"x": 0.03, "y": 0.04})
        with self.assertRaisesRegex(Rejection, "UNCERTIFIED_SOLUTION"):
            graph.certify({"status": "solved", "points": [[0.0, 0.0], [0.04, 0.03]]})
        with self.assertRaisesRegex(Rejection, "UNDERCONSTRAINED"):
            PointGraph(dict(req, constraints=[eq("distance", "$r")])).certify(actual)
        with self.assertRaisesRegex(Rejection, "EXPECTED_SYMBOL"):
            PointGraph(dict(req, constraints=[{**eq("distance", "$r"), "value": 0.05}]))
        with self.assertRaisesRegex(Rejection, "WORLD_BOUNDS"):
            graph.certify({"status": "solved", "points": [[0.0, 0.0], [501.0, 0.0]]})
        mixed = PointGraph(
            {
                **req,
                "unknowns": ["v"],
                "constraints": [
                    {"kind": "coincident", "a": ["$dx", "$dx"], "b": ["$v", "$v"]}
                ],
            }
        )
        result = {
            "status": "solved",
            "points": [[0.03, 0.03], [0.03, 0.03], [0.03, 0.03], [0.0, 0.0]],
        }
        self.assertEqual(mixed.certify(result)["values_m"], {"v": 0.03})

    def test_interface_change_invalidates_tickets_and_enters_model_encoding(self):
        w, r = adapter()
        model = Turns({"actions": [BOX]}, {"actions": [BOX]})
        s = EngineeringSession(
            model, CheckedGeometry(), JOB, solver=r, inspect_interfaces=True
        )
        self.addCleanup(s.close)
        initial = json.loads(s.messages[1]["content"])
        self.assertEqual(set(initial["operations"]), {"derive", "box"})
        self.assertEqual(initial["kernels"]["constraints"]["version"], "fixture-1")
        ticket = s.next()["ticket"]
        prefix = deepcopy(s.messages)
        self.assertFalse(s.update_interfaces(r))
        self.assertEqual(s.messages, prefix)
        w.version = "fixture-2"
        w.axes = [2]
        self.assertTrue(s.update_interfaces(r))
        self.assertEqual(s.accept(ticket)["status"], "stale")
        s.next()
        request = [
            json.loads(m["content"]) for m in model.inputs[-2] if m["role"] == "user"
        ]
        updated = next(x for x in request if x["event"] == "interfaces_updated")
        self.assertEqual(updated["kernels"]["constraints"]["version"], "fixture-2")
        self.assertNotIn("offset_z", updated["kernels"]["constraints"]["constraints"])
        self.assertEqual(request[-1]["event"], "encode_request")
        self.assertEqual(s.messages[: len(prefix)], prefix)

    def test_existing_solve_is_rechecked_and_recovers_after_reconnection(self):
        w, registry = adapter()
        step = {
            "op": "solve",
            "unknowns": ["copy_w"],
            "constraints": [{"kind": "equal_length", "known": "w"}],
        }
        model = Turns({"actions": [step, BOX]})
        session = EngineeringSession(
            model, CheckedGeometry(), JOB, solver=registry, inspect_interfaces=True
        )
        self.addCleanup(session.close)
        session.accept(session.next()["ticket"])
        old_ticket = session.continuation()["ticket"]
        w.disabled = {
            2: {"code": "SOLVER_LICENSE_MISSING"},
            3: {"code": "SOLVER_LICENSE_MISSING"},
        }
        session.update_interfaces(registry)
        self.assertEqual(session.next()["status"], "blocked")
        self.assertEqual(session.accept(old_ticket)["status"], "stale")
        self.assertEqual(session.history, [step])
        with self.assertRaisesRegex(Rejection, "INTERFACE_REBUILD_REQUIRED"):
            session.require_current_interfaces()
        with tempfile.TemporaryDirectory() as export_dir:
            with self.assertRaisesRegex(Rejection, "INTERFACE_REBUILD_REQUIRED"):
                session.export(export_dir)
            self.assertEqual(list(Path(export_dir).iterdir()), [])
        w.disabled = {}
        session.update_interfaces(registry)
        self.assertEqual(session.continuation()["status"], "ready")
        self.assertEqual(session.program.symbols["copy_w"], 0.02)

    def test_incompatible_header_protocol_never_advertises_a_solve(self):
        class Incompatible(FixtureWorker):
            def call(self, action, payload=None):
                out = super().call(action, payload)
                if action == "describe":
                    out["headers_sha256"] = "2" * 64
                return out

        info = SGGCS(".", worker=Incompatible()).refresh()
        self.assertEqual(info["code"], "SOLVER_INTERFACE_MISMATCH")
        self.assertEqual(info["constraints"], [])

    def test_saved_predictions_are_invalidated_when_the_site_changes(self):
        w, r = adapter()
        model = Turns({"actions": [BOX], "finish": {"plate": "@plate"}})
        with tempfile.TemporaryDirectory() as f:
            p = Path(f)
            (p / "project.json").write_text(json.dumps(JOB))
            make = lambda: Workbench(
                CheckedGeometry, p, solver=r, provider_factory=lambda *_: model
            )
            bench = make()
            offer = bench.session.next()
            self.assertEqual(offer["status"], "proposed")
            bench._save()
            bench.close()
            w.version = "fixture-2"
            restored = make()
            try:
                self.assertEqual(restored.session.continuation()["status"], "ready")
                self.assertEqual(restored.session.history, [])
                trace = json.loads((p / "project.json").read_bytes())["trace"]
                self.assertEqual(
                    json.loads(trace["messages"][-1]["content"])["event"],
                    "interfaces_updated",
                )
            finally:
                restored.close()
