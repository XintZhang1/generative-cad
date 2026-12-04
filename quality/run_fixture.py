"""Run or replay a model-directed shop project, including a real mid-batch designer edit."""

import json
from pathlib import Path

from deepseek_api import DeepSeek
from intranet.session import EngineeringSession
from intranet.sgk import SGK
from quality.rover_fixture import EDIT, ROOT, oracle, work_order


def experiment(geometry, model, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    session = EngineeringSession(model, geometry, work_order(), verify=oracle)
    changed = False
    interruption = None
    try:
        for _ in range(80):
            offer = session.next()
            if offer["status"] == "rejected":
                continue
            if offer["status"] != "proposed":
                raise RuntimeError(str(offer))
            if not changed and len(session.history) >= 2 and session.program.bodies:
                prior = offer
                interruption = session.edit(EDIT, bindings={"stock_h": .010}, expected_revision=offer["revision"])
                interruption["old_ticket"] = session.accept(prior["ticket"])["status"]
                changed = True
                continue
            outcome = session.accept(offer["ticket"])
            if outcome["status"] == "complete":
                if not changed:
                    raise RuntimeError("No design intervention occurred")
                session.export(output)
                return session.trace(), interruption
        raise RuntimeError("Experiment exceeded its operation budget")
    finally:
        data = session.trace()
        data["interruption"] = interruption
        (output/"trace.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        session.close()


def local_sgk():
    return SGK(ROOT/".cad/sgk-build/Release/cad_sgk.exe", ROOT/".cad/sgk-sdk/SGGK/x64-win/bin",
               sdk_version="1.4.10")


if __name__ == "__main__":
    trace, interruption = experiment(local_sgk(), DeepSeek(), ROOT/"out/rover-drill-fixture")
    print(json.dumps({"accepted": len(trace["history"]), "change": interruption, "result": trace["result"]}))
