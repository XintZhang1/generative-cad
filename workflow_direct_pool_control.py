"""Direct, one-request-per-fixture DeepSeek control for the two public passage fixtures."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from deepseek_api import DeepSeek, EFFORT, FAMILY, MODEL, ProviderError
from workflow_design_fixture import load_fixture
from workflow_train import write_json


REQUESTED = 16
INSTRUCTION = (
    "Design complete executable CAD proposals for the supplied neutral work package. "
    "Output a JSON object with a single 'plans' array. Each entry is an array of actions; "
    "each action is an array of symbolic string tokens (operation first, operands next). "
    "Aim for the requested number of candidate programs. Prefer physically distinct, feasible "
    "designs; if the feasible space is exhausted, a shorter array is allowed. "
    "Use only the visible geometry, references and instruction signatures. Each program must "
    "release one pipe passage in the transverse member, preserve clearance under changes of "
    "pipe diameter, and end with its own OP.FINISH. Do not provide prose or example placeholders."
)
SIGNATURES = {
    "OP.cut_passage": {
        "operands": ["host_ref", "route_ref"],
        "contract": "Subtract a cylindrical through opening for the located host/route pair using the previously bound bore. One cut per program.",
    },
    "OP.derive_bore": {
        "operands": ["REL.sum", "length_ref", "length_ref"],
        "contract": "Bind one bore diameter to the sum of two in-scope length references. One expression per program.",
    },
    "OP.FINISH": {
        "operands": [],
        "contract": "Finish the complete program after its cut.",
    },
    "OP.locate_crossing": {
        "operands": ["route_ref", "host_ref"],
        "contract": "Resolve a crossing of the visible route at the transverse host. One location per program.",
    },
}


def count_results(checks):
    effects = Counter(row["effect_key"] for row in checks if row["status"] == "pass")
    return dict(
        valid_plans=sum(effects.values()),
        distinct_physical_effects=len(effects),
        repeated_valid_effects=sum(effects.values()) - len(effects),
        effects=dict(effects),
    )


def direct_trial(fixture, provider):
    payload = dict(
        context=fixture.context(), requested=REQUESTED, allowed_signatures=SIGNATURES
    )
    result = dict(
        request=payload,
        requested=REQUESTED,
        model=FAMILY,
        api_model=MODEL,
        effort=EFFORT["assist"],
        local_decoder_eos_observed=None,
    )
    start = perf_counter()
    try:
        reply = provider.generate("assist", INSTRUCTION, payload)
    except (ProviderError, ValueError) as err:
        result.update(
            generation_seconds=perf_counter() - start,
            provider_status="failed",
            error=str(err),
            returned_plans=None,
            scored_plans=0,
            **count_results([]),
        )
        return result
    result.update(
        generation_seconds=perf_counter() - start,
        provider_status="completed",
        finish_reason="stop",
        raw_response=reply,
    )
    if set(reply) != {"plans"} or not isinstance(reply["plans"], list):
        result.update(
            schema="invalid", returned_plans=None, scored_plans=0, **count_results([])
        )
        return result
    plans = reply["plans"]
    # The full reply is retained above. Excess draws are outside the equal-budget comparison.
    scored = plans[:REQUESTED]
    start = perf_counter()
    checks = [fixture.replay_complete_program(plan) for plan in scored]
    result.update(
        schema="valid",
        returned_plans=len(plans),
        scored_plans=len(scored),
        distinct_returned_programs=len({json.dumps(p, sort_keys=True) for p in plans}),
        replay_seconds=perf_counter() - start,
        checks=checks,
        **count_results(checks),
    )
    return result


def local_controls(fixture, folder):
    rows = []
    for model in ("compact", "large"):
        for mode in ("same_prefix", "object_focus"):
            path = folder / f"{model}-{fixture.name}-{mode}.json"
            source = path.read_bytes()
            report = json.loads(source)
            paths = report["paths"]
            if (report["model"], report["fixture"], report["mode"], len(paths)) != (
                model,
                fixture.name,
                mode,
                REQUESTED,
            ) or report["draws"] != REQUESTED:
                raise ValueError(
                    f"Unexpected fixture, mode or candidate budget in {path}."
                )
            if mode == "same_prefix" and any(p["view"] is not None for p in paths):
                raise ValueError("Same-prefix control contains an object-focus input.")
            checks = [fixture.verify_sequence(p["packets"]) for p in paths]
            rows.append(
                dict(
                    model=model,
                    mode=mode,
                    source_sha256=sha256(source).hexdigest(),
                    checkpoint_sha256=report["checkpoint_sha256"],
                    draws=len(paths),
                    generation_seconds=report["generation_seconds"],
                    **count_results(checks),
                )
            )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Call DeepSeek on the two built-in public fixtures.",
    )
    cli.add_argument(
        "--folder", type=Path, default=Path("out/workflow-diversity/native-pilot")
    )
    cli.add_argument(
        "--out", type=Path, default=Path("out/workflow-diversity/direct-control.json")
    )
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a new output path for a new control experiment.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        instruction=INSTRUCTION,
        fixtures={},
        scope=(
            "Public geometry with imposed routes. A single online JSON completion per neutral fixture; "
            "the provider receives the action signatures and chooses how many complete programs to return. "
            "Warm local generation from stored actual packets uses a fixed 16 draws. Remote latency includes "
            "the verified model-list request and completion; no ranking calls or geometry replay in either generation timer."
        ),
    )
    provider = DeepSeek(completion_budget=8192)
    for name in ("kcs", "napa"):
        fixture = load_fixture(name)
        local = local_controls(fixture, args.folder)
        online = direct_trial(fixture, provider)
        report["fixtures"][name] = dict(direct=online, local=local)
        write_json(args.out, report)
        print(
            name,
            online["provider_status"],
            online["returned_plans"],
            online["valid_plans"],
            online["distinct_physical_effects"],
            round(online["generation_seconds"], 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
