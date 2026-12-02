"""Offline compact-CPU next-action workflow. Measurements and speculative edits stay in the kernel."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import torch

from cad_cpu_decode import decode
from cad_kernel_loop import CompileFailure, NativePassage, PassageSession
from cad_ref_compiler import ReferenceCompiler
from workflow_design_fixture import load_fixture
from workflow_int8 import FORMAT
from workflow_runtime import WorkflowPredictor
from workflow_train import write_json


def feedback_tokens(packet, diagnostic):
    # The frozen model can read the operation and live symbol IDs in this diagnostic.
    # Keep the structured error code separately: it can be out of the old vocabulary.
    reserved = {"TASK", "KERNEL", "HISTORY", "<pad>", "<predict>", "<end>", "<unknown>"}
    tokens = [
        "STATE.PARTIAL",
        diagnostic["code"],
        *packet["tokens"],
        *diagnostic.get("feedback", ()),
    ]
    return [t for t in tokens if isinstance(t, str) and t and t not in reserved]


def observed(node):
    return dict(
        material=dict(node.material),
        faces=node.faces,
        cylinders=node.cylinders,
        volume_mm3=node.volume_mm3,
        passed_edits=node.passed_edits,
    )


def walk(
    engine,
    session,
    start,
    role,
    *,
    mode="resample",
    seed=0,
    temperature=0.0,
    attempts=3,
    horizon=6,
    sparse=True,
    decode_action=decode,
):
    """Repeated one-action proposals on a private branch. Accepting one is a separate user operation."""
    if (
        mode not in {"plain", "mask", "resample", "repair"}
        or attempts < 1
        or horizon < 1
    ):
        raise ValueError("Invalid decoding mode or budget")
    retry_limit = attempts if mode in {"resample", "repair"} else 1
    branch, traces, visits = [start], [], Counter()
    hints = []
    required_edit = None
    while len(branch) <= horizon and not branch[-1].finished:
        parent = branch[-1]
        visit = visits[parent.steps]
        if visit >= retry_limit or len(traces) >= horizon * retry_limit:
            break
        visits[parent.steps] += 1
        context = session.kernel.context(parent, role)
        compiler = (
            ReferenceCompiler(context, bore_rule=True) if mode != "plain" else None
        )
        draw_seed = seed + (len(parent.steps) - len(start.steps)) * 1009 + visit * 7919
        # With a deterministic first proposal a retry must change either prompt or sampling.
        draw_temperature = 1.0 if visit and temperature == 0 else temperature
        packet = decode_action(
            engine,
            context,
            compiler,
            feedback=hints if mode == "repair" else (),
            temperature=draw_temperature,
            seed=draw_seed,
            sparse=sparse,
        )
        event = dict(
            depth=len(parent.steps),
            try_at_prefix=visit + 1,
            context=context,
            observation=observed(parent),
            draw_seed=draw_seed,
            temperature=draw_temperature,
            packet=packet,
        )
        traces.append(event)
        try:
            child = session.prepare(parent, packet)
            branch.append(child)
            event["outcome"] = "accepted"
            event["next_observation"] = observed(child)
            hints = []
        except CompileFailure as err:
            event.update(
                outcome="rejected", diagnostic=err.diagnostic, rewind=err.rewind
            )
            if err.diagnostic["code"].startswith("CACHE_") or retry_limit == 1:
                break
            if err.rewind is not None:
                offset = err.rewind - len(start.steps)
                if not 0 <= offset < len(branch):
                    required_edit = dict(
                        step_index=err.rewind, diagnostic=err.diagnostic
                    )
                    break
                branch = branch[: offset + 1]
            hints = feedback_tokens(packet, err.diagnostic)
    node = branch[-1]
    program = node.steps[len(start.steps) :]
    route = next((s[1] for s in node.steps if s[0] == "OP.locate_crossing"), None)
    chosen = next(
        (
            k
            for k, (ref, _) in session.kernel.scene.route_symbols.items()
            if ref == route
        ),
        None,
    )
    return branch, dict(
        mode=mode,
        focus=role,
        finished=node.finished,
        selected_service=chosen,
        intent_pass=node.finished and chosen == role,
        program=program,
        required_edit=required_edit,
        events=traces,
    )


def compact_runtime(path):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        data = torch.load(stream, map_location="cpu", weights_only=True)
        if data.get("format") != FORMAT or data["architecture"]["width"] != 384:
            raise ValueError(
                "This experiment uses the compact standalone CPU INT8 decoder"
            )
        from workflow_int8 import restore_cpu

        model = restore_cpu(data)
    return WorkflowPredictor(
        model,
        data["vocab"],
        data["architecture"]["context"],
        "cpu",
        data["output_limit"],
    ), digest


def branches(engine, session, start=None, *, mode="resample"):
    base = session.current if start is None else start
    return {
        role: walk(engine, session, base, role, mode=mode)
        for role in sorted(session.kernel.scene.route_symbols)
    }


def branch_evidence(engine, session, fixture, *, online=False, adapter=None):
    from deepseek_api import DeepSeek
    from workflow_semantic_rank import rank_cases

    # A caller can keep serving the current revision while this single worker fills speculative edges.
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as worker:
        plans = worker.submit(branches, engine, session, session.current).result()
    compute_s = perf_counter() - started
    candidates, exposed = [], {}
    for role, (path, result) in plans.items():
        if not result["finished"] or len(path) < 2:
            continue
        terminal = path[-1]
        actual = result["selected_service"]
        if actual in exposed:
            continue
        ident = f"P{len(exposed) + 1}"
        exposed[actual] = (ident, path)
        candidates.append(
            dict(
                id=ident,
                action=[list(s) for s in terminal.steps],
                kernel=dict(
                    status="pass",
                    scope="native edited through-passage",
                    observations=dict(
                        service=actual, checks=list(terminal.passed_edits)
                    ),
                ),
            )
        )
    local_order = [r["id"] for r in candidates]
    brief_cases = [
        dict(
            id=b["id"],
            task=b["task"],
            state=session.kernel.context(session.current),
            candidates=candidates,
            local_order=local_order,
        )
        for b in fixture.briefs()
    ]
    rankings = rank_cases(
        brief_cases, DeepSeek(completion_budget=8192) if online else None
    )
    learned = {}
    if adapter is not None and exposed:
        actions = [list(path[1].steps[-1]) for _, path in exposed.values()]
        for target in sorted(session.kernel.scene.route_symbols):
            # This control uses an explicit local work-order role. The independent language baseline reads the brief.
            scores = adapter.scores(
                engine, session.kernel.context(session.current, target), actions
            )
            chosen = list(exposed)[max(range(len(scores)), key=scores.__getitem__)]
            learned[target] = dict(
                chosen=chosen, correct=chosen == target, logits=scores
            )
    picks = []
    for row in rankings:
        actual = next(
            (role for role, (i, _) in exposed.items() if i == row["selected"]), None
        )
        check = {
            "status": "pass" if actual else "unknown",
            "witness": {"service": actual},
        }
        picks.append(
            dict(
                brief=row["id"],
                source=row["source"],
                selected_service=actual,
                preferred=bool(actual and fixture.preferred(row["id"], check)),
            )
        )
    return plans, dict(
        precompute_seconds=compute_s,
        work_orders=picks,
        learned=learned,
        verified_services=list(exposed),
        next_proposals={r: result["program"][:1] for r, (_, result) in plans.items()},
    )


def checked_edit(engine, session, plans):
    complete = [
        path for path, result in plans.values() if result["finished"] and len(path) >= 3
    ]
    if not complete:
        return {"status": "no_completed_precomputed_branch"}
    path = complete[-1]
    start = perf_counter()
    session.choose(path[1])
    selection_s = perf_counter() - start
    # Change a driving parameter and move the member with an already accepted prefix.
    role = next(role for role, (p, _) in plans.items() if p is path)
    before = session.current
    scene = session.kernel.scene
    edited = session.edit(
        station=before.view.station + 0.05,
        diameters={
            role: scene.dimensions(before.view.station, {})[
                scene.route_symbols[role][1]
            ]
            * 1.07
        },
    )
    try:
        session.choose(path[2])
    except CompileFailure as err:
        invalidation = err.diagnostic["code"]
    else:
        raise AssertionError("A cached child from previous geometry was accepted")
    rebuilt, result = walk(engine, session, edited, role)
    for child in rebuilt[1:]:
        session.choose(child)
    return dict(
        status="rebuilt",
        chosen_service=role,
        select_seconds=selection_s,
        preserved_steps=edited.steps,
        old_ticket=invalidation,
        old_revision=before.view.revision,
        new_revision=edited.view.revision,
        old_readback=observed(before),
        new_readback=observed(edited),
        finished=result["finished"],
        intent_pass=result["intent_pass"],
        final_observation=observed(session.current),
    )


def run(args):
    if args.seeds < 1:
        raise ValueError("At least one seed is required")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    engine, digest = compact_runtime(args.checkpoint)
    adapter = None
    if args.adapter:
        from cad_loop_learning import load_adapter

        adapter = load_adapter(args.adapter, digest)
    report = dict(
        checkpoint_sha256=digest,
        device="cpu",
        threads=args.threads,
        seeds=args.seeds,
        temperature=args.temperature,
        fixtures={},
    )
    with (args.out / "traces.jsonl").open("w", encoding="utf8") as traces:
        for name in ("kcs", "napa"):
            fixture = load_fixture(name)
            kernel = NativePassage(fixture)
            session = PassageSession(kernel)
            outcomes = {}
            for mode in ("plain", "mask", "resample", "repair"):
                counts = Counter()
                for index in range(args.seeds):
                    for role in sorted(kernel.scene.route_symbols):
                        _, result = walk(
                            engine,
                            session,
                            session.current,
                            role,
                            mode=mode,
                            seed=911 + index * 47,
                            temperature=args.temperature,
                        )
                        counts["episodes"] += 1
                        counts["intent_pass"] += int(result["intent_pass"])
                        counts["finished"] += int(result["finished"])
                        rejected = [
                            e for e in result["events"] if e["outcome"] == "rejected"
                        ]
                        counts["rejected_attempts"] += len(rejected)
                        counts["recovered_after_rejection"] += int(
                            bool(rejected) and result["intent_pass"]
                        )
                        counts["model_calls"] += len(result["events"])
                        traces.write(
                            json.dumps(dict(fixture=name, seed_index=index, **result))
                            + "\n"
                        )
                outcomes[mode] = dict(counts)
            # Use an empty cache for the precomputation measurement.
            session = PassageSession(kernel)
            plans, branch_report = branch_evidence(
                engine, session, fixture, online=args.deepseek, adapter=adapter
            )
            report["fixtures"][name] = dict(
                rollouts=outcomes,
                precomputation=branch_report,
                selection_and_edit=checked_edit(engine, session, plans),
            )
            print(name, outcomes, flush=True)
    with (args.out / "traces.jsonl").open("rb") as stream:
        report["trace_sha256"] = file_digest(stream, "sha256").hexdigest()
    write_json(args.out / "report.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seeds", type=int, default=6)
    cli.add_argument("--temperature", type=float, default=1.4)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--adapter", type=Path)
    cli.add_argument(
        "--deepseek",
        action="store_true",
        help="Rank only public fixture work orders with DeepSeek",
    )
    run(cli.parse_args())
