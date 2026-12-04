import asyncio
import importlib.util
import json
import socket
import threading
import unittest
from tempfile import TemporaryDirectory
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from intranet.chat_types import ProviderTurn
from intranet.compiler import Program, Rejection, NativeOperation
from intranet.providers import ChatCompletions, SolverRegistry
from intranet.session import EngineeringSession

ROOT = Path(__file__).resolve().parent
JOB = {"brief": "A test plate", "units": "m", "outputs": ["plate"], "bindings": {"z": 0, "w": .02}}
BOX = {"op": "box", "id": "plate", "args": ["$z","$z","$z","$w","$w","$w"]}
DERIVE = {"op": "derive", "id": "w2", "args": ["twice","$w"]}


class RecordedGeometry:
    def describe(self):
        return {"id": "test", "version": "1"}

    def inspect(self, commands, *, probes=(), exports=()):
        return [{"volume_m3": c[-1]**3} for c in commands], []

    def close(self):
        pass


class Turns:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)
        self.inputs = []

    def encode_feedback(self, messages):
        self.inputs.append(list(messages))
        return ProviderTurn(None, "OBS/" + str(len(messages)), {"purpose": "environment_encoding"})

    def generate_turn(self, task, messages):
        self.inputs.append(list(messages))
        value = next(self.decisions)
        return ProviderTurn(value, json.dumps(value), {"purpose": "decision"})


class SolverFixture:
    def describe(self):
        return {"protocol": "cad-constraints/1", "id": "unit-test-equality", "version": "1",
                "units": "m", "constraints": ["equal_length"]}

    def solve(self, request):
        return {"status": "solved", "values_m": {"copy_w": request["known_m"]["w"]},
                "max_residual_m": 0., "degrees_of_freedom": 0}


class SessionTests(unittest.TestCase):
    def test_edit_invalidates_precomputation_and_rebuilds_the_prefix(self):
        model = Turns({"actions": [BOX,DERIVE]}, {"finish": {"plate":"@plate"}})
        s = EngineeringSession(model, RecordedGeometry(), JOB)
        first = s.next()
        self.assertEqual(first["next"], BOX)
        self.assertNotIn("actions", first)
        self.assertEqual(s.next(), first)
        self.assertEqual(s.accept(first["ticket"])["status"], "accepted")
        next_offer = s.next()
        self.assertEqual(s.edit("thicker", bindings={"w": .04})["discarded"], 1)
        self.assertEqual(s.accept(next_offer["ticket"])["status"], "stale")
        self.assertEqual(s.observe()["bodies"]["plate"]["volume_m3"], .04**3)
        final = s.next()
        self.assertEqual(s.accept(final["ticket"])["status"], "complete")
        content = [m["content"] for m in model.inputs[-1]]
        self.assertTrue(any("designer_edit" in m and "thicker" in m for m in content))
        self.assertEqual(model.inputs[-1][:-2], model.inputs[-2])
        s.close()
        self.assertEqual(s.next()["status"], "stopped")

    def test_inflight_model_response_cannot_resurrect_a_superseded_branch(self):
        entered, release = threading.Event(), threading.Event()
        class Slow(Turns):
            def generate_turn(self, task, messages):
                entered.set()
                release.wait(5)
                return super().generate_turn(task, messages)
        s = EngineeringSession(Slow({"actions": [BOX]}), RecordedGeometry(), JOB)
        results = []
        thread = threading.Thread(target=lambda: results.append(s.next()))
        thread.start()
        self.assertTrue(entered.wait(5))
        s.edit("Change the width", bindings={"w": .03})
        release.set()
        thread.join(5)
        self.assertEqual(results[0]["status"], "superseded")
        self.assertEqual(s.observe()["bodies"], {})
        self.assertTrue(s.receipts[-1]["superseded"])

    def test_no_solver_registered_and_failure_does_not_commit(self):
        sol = {"op":"solve","unknowns":["copy_w"],"constraints":[{"kind":"equal_length","known":"w"}]}
        s = EngineeringSession(Turns({"actions":[BOX, sol, DERIVE]}), RecordedGeometry(), JOB)
        s.accept(s.next()["ticket"])
        fail = s.accept(s.next()["ticket"])
        self.assertEqual(fail["code"], "SOLVER_NOT_REGISTERED")
        self.assertEqual(s.observe()["accepted"], 1)
        self.assertEqual(s.observe()["capabilities"]["constraints"], {"status": "not_registered"})
        self.assertNotIn("w2", s.program.symbols)
        registry = SolverRegistry()
        registry.register(SolverFixture())
        s = EngineeringSession(Turns({"actions":[sol]}), RecordedGeometry(), JOB, solver=registry)
        s.accept(s.next()["ticket"])
        self.assertEqual(s.observe()["symbols_m"]["copy_w"], .02)
        s.edit("wider", bindings={"w": .03})
        self.assertEqual(s.observe()["symbols_m"]["copy_w"], .03)
        class Bad(SolverFixture):
            def solve(self, request):
                return {"status":"solved","values_m":{"copy_w":float("nan")},"max_residual_m":1,"degrees_of_freedom":0}
        bad = SolverRegistry()
        bad.register(Bad())
        with self.assertRaisesRegex(Rejection, "UNCERTIFIED_SOLUTION"):
            bad.solve(["copy_w"], sol["constraints"], {"w": .04})

    def test_joint_batch_finish_and_mandatory_solver(self):
        job = dict(JOB, required_constraint_solves=[{"unknowns":["copy_w"],
                        "constraints":[{"kind":"equal_length","known":"w"}]}])
        model = Turns({"actions":[BOX],"finish":{"plate":"@plate"}})
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"trace.json"
            session = EngineeringSession(model, RecordedGeometry(), job, audit_path=dest)
            session.accept(session.next()["ticket"])
            self.assertEqual(session.next()["next"], {"finish":{"plate":"@plate"}})
            self.assertEqual(session.accept(session.next()["ticket"])["code"], "SOLVER_NOT_REGISTERED")
            session.close()
            report = json.loads(dest.read_bytes())
            self.assertEqual(report["diagnostics"][0]["committed_prefix"],1)
            self.assertIsNone(report["result"])

    def test_archive_audits_actual_wire_inputs_and_detects_changed_edit(self):
        from intranet.replay import audit
        path = ROOT/"examples/rover-drill-fixture.session.json"
        archive = json.loads(path.read_bytes())
        audit(archive)
        for m in archive["messages"]:
            if m["role"] == "user" and json.loads(m["content"]).get("event") == "designer_edit":
                m["content"] = m["content"].replace("10 mm","20 mm")
                break
        with self.assertRaises(ValueError):
            audit(archive)

    def test_symbolic_compiler_and_private_operation_registration(self):
        op = NativeOperation(("$width",), lambda width: ("site_cuboid", width))
        p = Program.start({"z":0, "w":.02, "x":499.999}, [], {"site_cube": op})
        p.append({"id":"site_stock","op":"site_cube","args":["$w"]})
        self.assertEqual(p.commands, [("site_cuboid",.02)])
        with self.assertRaisesRegex(Rejection,"WORLD_RANGE"):
            p.append(dict(BOX,args=["$x","$z","$z","$w","$w","$w"]))
        with self.assertRaisesRegex(Rejection,"UNKNOWN_SYMBOL"):
            p.append(dict(BOX,args=[0,"$z","$z","$w","$w","$w"]))
        self.assertEqual(len(p.commands),1)

    def test_compatible_local_http_and_real_mcp_client(self):
        if importlib.util.find_spec("mcp") is None:
            self.skipTest("install the intranet profile to exercise its official MCP transport")
        bodies, headers = [], []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.server.test_case.assertEqual(self.path, "/v1/chat/completions")
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(payload)
                headers.append(self.headers.get("Authorization"))
                content = "OBS/HTTP" if len(bodies)==1 else json.dumps({"actions":[BOX]})
                wire = json.dumps({"model":"local-contract","choices":[{"message":{"content":content},
                                   "finish_reason":"stop"}],"usage":{"prompt_tokens":22,"prompt_tokens_details":{"cached_tokens":12}}}).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(wire)))
                self.end_headers()
                self.wfile.write(wire)
            def log_message(self, *args):
                pass
        endpoint = ThreadingHTTPServer(("127.0.0.1",0), Handler)
        endpoint.test_case = self
        serving = threading.Thread(target=endpoint.serve_forever,daemon=True)
        serving.start()
        model = ChatCompletions(f"http://127.0.0.1:{endpoint.server_port}/v1","local-contract")
        s = EngineeringSession(model, RecordedGeometry(), JOB)
        async def use_mcp():
            import httpx
            import uvicorn
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
            from intranet.server import create_app
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0))
                server = uvicorn.Server(uvicorn.Config(create_app(s), log_level="error"))
                task = asyncio.create_task(server.serve(sockets=[sock]))
                try:
                    for _ in range(200):
                        if server.started:
                            break
                        await asyncio.sleep(.01)
                    url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
                    async with httpx.AsyncClient(trust_env=False) as http, streamable_http_client(url, http_client=http) as (r,w,_):
                        async with ClientSession(r,w) as client:
                            await client.initialize()
                            tools = {t.name for t in (await client.list_tools()).tools}
                            self.assertIn("cad_preview",tools)
                            self.assertNotIn("register_solver",tools)
                            async def call(tool,args=None):
                                result = await client.call_tool(tool,args or {})
                                self.assertFalse(result.isError,result.content)
                                return json.loads(result.content[0].text)
                            offer = await call("cad_next")
                            self.assertEqual(offer["next"],BOX)
                            accepted = await call("cad_accept",{"ticket":offer["ticket"]})
                            self.assertEqual(accepted["status"],"accepted")
                            self.assertEqual((await call("cad_observe"))["accepted"],1)
                finally:
                    server.should_exit = True
                    await task
        try:
            asyncio.run(use_mcp())
        finally:
            endpoint.shutdown()
            endpoint.server_close()
            serving.join()
            s.close()
        self.assertEqual(len(bodies),2)
        self.assertEqual(headers,[None,None])
        self.assertEqual(set(bodies[0]),{"model","max_tokens","messages"})
        self.assertTrue(all(b["model"]=="local-contract" for b in bodies))
        self.assertEqual(s.receipts[-1]["prompt_cache_hit_tokens"],12)

    @unittest.skipUnless((ROOT/".cad/sgk-build/Release/cad_sgk.exe").is_file(), "requires the local licensed SGK")
    def test_native_worker_uses_metric_geometry_keeps_operands_and_recovers(self):
        from quality.run_fixture import local_sgk
        g = local_sgk()
        prefix = [("box",0,0,0,.08,.03,.01), ("cylinder",.02,.01,-.002,.003,.014), ("cut",0,1,1e-8)]
        try:
            obs,pts = g.inspect(prefix,probes=[(0,(.02,.01,.005)),(2,(.02,.01,.005))])
            self.assertEqual(pts,["inside","outside"])
            edges = g.edge_tolerances(prefix, 2)
            self.assertEqual(len(edges["native_m"]), obs[2]["edges"])
            self.assertGreaterEqual(min(edges["effective_m"]), 1e-5)
            self.assertAlmostEqual(obs[0]["volume_m3"],.08*.03*.01,places=15)
            self.assertEqual(g.inspect(prefix[:1])[0],obs[:1])
            with self.assertRaises(Rejection):
                g.inspect(prefix+[("cut",0,0,1e-8)])
            self.assertEqual(g.inspect(prefix)[0],obs)
        finally:
            g.close()
