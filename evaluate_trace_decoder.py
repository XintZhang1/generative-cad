"""Closed-loop GPU decoder ablation on held-out public geometry and actual design documents."""

from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

from cad_decision_loop import DecisionLoop
from cad_environment import CadEnvironment
from cad_next_step import open_environment
from deepseek_api import ProviderTurn
from environment_study import jobs
from environment_trace import encode
from evidence import ROOT
from local_trace_decoder import LocalTraceDecoder
from scene_generation import dump
from workflow_design_fixture import load_fixture


class PrefixThenDecoder:
    def __init__(self, actions, decoder):
        self.prefix = iter(actions)
        self.decoder = decoder

    def generate_turn(self, mode, messages):
        action = next(self.prefix, None)
        if action is not None:
            return ProviderTurn(action, encode(action), {"model": "test_prefix"})
        return self.decoder.generate_turn(mode, messages)


def repair_probe(checkpoint, use_feedback):
    decoder = LocalTraceDecoder(checkpoint, use_feedback=use_feedback)
    doc = json.loads((ROOT / "examples/bicycle_pivot_sleeve.json").read_bytes())
    cases = []
    for name, args in {
        "undersized": ["$edge_radius"],
        "oversized": ["$outside"],
        "blind": ["$bore", "$edge_radius"],
    }.items():
        seed = [
            {"kind": "cad", "step": ["prior_cut", "plane", "hole", args]},
            {"kind": "finish"},
        ]
        records = []
        loop = DecisionLoop(
            CadEnvironment(doc),
            PrefixThenDecoder(seed, decoder),
            journal=records.append,
        )
        first = loop.suggest()
        loop.accept(first["ticket"], actor="test_prefix")
        initial_bore = loop.current.bore
        if initial_bore["status"] != "unmet":
            raise ValueError(
                "The intervention did not produce the intended native defect."
            )
        adopted = []
        for _ in range(4):
            result = loop.suggest()
            if result["status"] != "verified":
                break
            adopted.append(result["decision"])
            loop.accept(result["ticket"], actor="speculative_rollout")
            if loop.closed:
                break
        else:
            result = {"status": "step_limit"}
        rejection = next((r["detail"] for r in records if r["event"] == "feedback"), {})
        if "through-bore" not in rejection.get("detail", ""):
            raise ValueError("The environment did not reject the premature finish.")
        cases.append(
            {
                "case": name,
                "start_bore": initial_bore,
                "finish_rejection_code": rejection["code"],
                "actions": adopted,
                "stop": "finished" if loop.closed else result["status"],
                "model_calls": sum(
                    r["event"] == "decision"
                    and r["receipt"].get("model") == decoder.family
                    for r in records
                ),
                "end_bore": loop.current.bore,
                "traction": loop.current.cae["status"],
                "passed": loop.closed
                and loop.current.bore["status"] == "verified"
                and loop.current.cae["status"] == "within_limit",
            }
        )
    return {
        "checkpoint": checkpoint.name,
        "show_errors": use_feedback,
        "passed": sum(c["passed"] for c in cases),
        "cases": cases,
    }


def evaluate(checkpoint, condition, folder, mcp=False):
    provider = LocalTraceDecoder(checkpoint, use_feedback=condition != "blind_retries")
    rows = []
    for key, args, fixture, expected in jobs():
        source = Namespace(
            fixture=fixture,
            work_order=args[-1] if fixture else None,
            document=None if fixture else Path(args[-1]),
            context=None,
            mode="local",
        )
        if mcp:
            from cad_mcp import connect

            adapter = connect(source)
        else:
            adapter = nullcontext(open_environment(source))
        log = folder / (checkpoint.stem + "-" + condition + "-" + key + ".jsonl")
        with adapter as env, log.open("x", encoding="utf8") as stream:
            records = []

            def journal(event):
                records.append(event)
                stream.write(encode(event) + "\n")

            loop = DecisionLoop(
                env,
                provider,
                repair_rounds=1 if condition == "one_attempt" else 5,
                journal=journal,
            )
            start = perf_counter()
            actions = []
            for _ in range(8):
                response = loop.suggest()
                if response["status"] != "verified":
                    break
                actions.append(response["decision"])
                loop.accept(response["ticket"], actor="speculative_rollout")
                if loop.closed:
                    break
            else:
                response = {"status": "step_limit"}
            obs = loop.observe()
            receipts = [r["receipt"] for r in records if r["event"] == "decision"]
            result = {
                "case": key,
                "decisions": len(receipts),
                "verified_finish": loop.closed,
                "model_ms": round(1000 * sum(r["elapsed_s"] for r in receipts), 1),
                "loop_ms": round(1000 * (perf_counter() - start), 1),
                "stop": "finished" if loop.closed else response["status"],
                "rejected_checks": [
                    r["detail"].get("code") for r in records if r["event"] == "feedback"
                ],
                "actions": actions,
            }
            if fixture:
                native = load_fixture(fixture)
                frames = [
                    a["tokens"] if a["kind"] == "passage" else ["OP.FINISH"]
                    for a in actions
                ]
                chosen = (
                    native.roles.get(frames[0][1])
                    if frames and len(frames[0]) > 1
                    else None
                )
                proof = (
                    native.verify_sequence(
                        [{"tokens": t, "ended": True} for t in frames]
                    )
                    if loop.closed
                    else {}
                )
                result.update(
                    selected_service=chosen,
                    expected_service=expected,
                    passed=loop.closed
                    and chosen == expected
                    and proof.get("status") == "pass",
                )
            else:
                result.update(
                    bore=obs["through_bore"]["status"],
                    cae=obs["cae"]["status"],
                    passed=loop.closed
                    and obs["through_bore"]["status"] == "verified"
                    and obs["cae"]["status"] == "within_limit",
                )
            rows.append(result)
    return {
        "transport": "stdio MCP" if mcp else "in-process",
        "condition": condition,
        "checkpoint": checkpoint.name,
        "passed": sum(r["passed"] for r in rows),
        "cases": rows,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--repair-probe",
        action="store_true",
        help="Replay three known bad cuts on one real workpiece.",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.repair_probe:
        report = a.out / "repair-probe.json"
        if report.exists():
            p.error("Choose a new output directory for the repair probe.")
        results = [
            repair_probe(a.training / (phase + ".pt"), show)
            for phase in ("sft", "dpo")
            for show in (False, True)
        ]
        dump(report, results)
        for row in results:
            print(row["checkpoint"], row["show_errors"], row["passed"], flush=True)
        raise SystemExit(0)
    results = []
    for phase in ("sft", "dpo"):
        for condition in ("one_attempt", "blind_retries", "environment_feedback"):
            results.append(evaluate(a.training / (phase + ".pt"), condition, a.out))
            dump(a.out / "report.json", results)
            print(phase, condition, results[-1]["passed"], flush=True)
    for phase in ("sft", "dpo"):
        results.append(
            evaluate(a.training / (phase + ".pt"), "mcp_feedback", a.out, mcp=True)
        )
        dump(a.out / "report.json", results)
        print(phase, "mcp_feedback", results[-1]["passed"], flush=True)
