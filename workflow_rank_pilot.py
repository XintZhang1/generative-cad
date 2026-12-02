"""Generate, replay and rerank complete local proposals for paired public outfitting tasks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from deepseek_api import DeepSeek, FAMILY
from workflow_design_fixture import load_fixture
from workflow_native_eval import FINISH
from workflow_proposal_pool import generate_pool
from workflow_runtime import WorkflowPredictor
from workflow_semantic_rank import action_tokens, prepare, rank_cases
from workflow_train import write_json


def rollouts(engine, fixture, role, draws, seed, max_steps):
    first = generate_pool(engine, fixture.context(role), draws=draws, seed=seed)
    paths = [[packet] for packet in first["packets"]]
    for depth in range(1, max_steps):
        groups = defaultdict(list)
        for index, path in enumerate(paths):
            last = path[-1]
            if last["ended"] and last["tokens"] and last["tokens"] != FINISH:
                groups[path[0]["temperature"]].append(index)
        if not groups:
            break
        for temperature, indices in groups.items():
            prompts = [
                fixture.context(role, [p["tokens"] for p in paths[i]]) for i in indices
            ]
            batch_seed = seed + depth * 1009 + indices[0]
            packets = engine.batch(prompts, temperature=temperature, seed=batch_seed)
            for slot, (index, packet) in enumerate(zip(indices, packets, strict=True)):
                paths[index].append(
                    dict(
                        packet,
                        temperature=temperature,
                        seed=batch_seed,
                        batch_index=slot,
                    )
                )
    return paths


def generate(args):
    args.folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    weights = {"compact": "compact", "large": "large-pointer"}
    for model, directory in weights.items():
        with (args.weights / directory / "best.pt").open("rb") as stream:
            checkpoint = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            engine = WorkflowPredictor.load(stream, device="cpu")
        for scene in ("kcs", "napa"):
            fixture = load_fixture(scene)
            for mode in ("same_prefix", "object_focus"):
                roles = (
                    [None] if mode == "same_prefix" else sorted(fixture.roles.values())
                )
                paths = []
                started = perf_counter()
                for index, role in enumerate(roles):
                    count = args.draws // len(roles) + int(
                        index < args.draws % len(roles)
                    )
                    generated = rollouts(
                        engine,
                        fixture,
                        role,
                        count,
                        args.seed + 977 * index,
                        args.max_steps,
                    )
                    paths.extend(dict(view=role, packets=path) for path in generated)
                elapsed = perf_counter() - started
                report = dict(
                    model=model,
                    checkpoint_sha256=checkpoint,
                    fixture=scene,
                    mode=mode,
                    draws=args.draws,
                    seed=args.seed,
                    max_steps=args.max_steps,
                    generation_seconds=elapsed,
                    paths=paths,
                )
                write_json(args.folder / f"{model}-{scene}-{mode}.json", report)
                print(model, scene, mode, len(paths), round(elapsed, 2), flush=True)


def checked_pool(fixture, paths):
    counts = Counter()
    representatives = {}
    checks = []
    raw_programs = set()
    malformed = 0
    for draw in paths:
        packets = draw.get("packets") if isinstance(draw, dict) else None
        if (
            not isinstance(packets, list)
            or not packets
            or not all(
                isinstance(p, dict) and action_tokens(p.get("tokens")) for p in packets
            )
        ):
            malformed += 1
            checks.append(
                dict(
                    status="fail",
                    effect_key=None,
                    witness={
                        "scope": "complete passage",
                        "finding": "Malformed or missing action tokens",
                    },
                )
            )
            continue
        raw_programs.add(tuple(tuple(p["tokens"]) for p in packets))
        check = fixture.verify_sequence(packets)
        checks.append(check)
        if check["status"] != "pass":
            continue
        effect = check["effect_key"]
        counts[effect] += 1
        if effect not in representatives:
            steps = [p["tokens"] for p in packets]
            witness = check["witness"]
            representatives[effect] = {
                "id": effect,
                "action": steps,
                "kernel": {
                    "status": "pass",
                    "scope": witness["scope"],
                    "observations": {k: v for k, v in witness.items() if k != "scope"},
                },
            }
    local_order = [key for key, _ in counts.most_common()]
    return (
        list(representatives.values()),
        local_order,
        checks,
        dict(
            draws=len(paths),
            token_distinct=len(raw_programs),
            malformed_draws=malformed,
            valid_draws=sum(counts.values()),
            distinct_physical_effects=len(counts),
            effect_frequencies=dict(counts),
        ),
    )


def rank(args):
    results, jobs = [], {}
    for model in ("compact", "large"):
        for scene in ("kcs", "napa"):
            fixture = load_fixture(scene)
            for mode in ("same_prefix", "object_focus"):
                path = args.folder / f"{model}-{scene}-{mode}.json"
                raw_bytes = path.read_bytes()
                data = json.loads(raw_bytes)
                if (data["fixture"], data["mode"], data["model"]) != (
                    scene,
                    mode,
                    model,
                ):
                    raise ValueError("Pool identity differs from its assigned fixture")
                started = perf_counter()
                candidates, order, checks, metrics = checked_pool(
                    fixture, data["paths"]
                )
                replay_seconds = perf_counter() - started
                record = dict(
                    model=model,
                    fixture=scene,
                    mode=mode,
                    **metrics,
                    pool_sha256=sha256(raw_bytes).hexdigest(),
                    checkpoint_sha256=data["checkpoint_sha256"],
                    generation_seconds=data["generation_seconds"],
                    replay_seconds=replay_seconds,
                    checks=checks,
                    briefs=[],
                )
                results.append(record)
                for brief in fixture.briefs():
                    case = dict(
                        id=scene + "/" + brief["id"],
                        task=brief["task"],
                        state=fixture.context(),
                        candidates=candidates,
                        local_order=order,
                    )
                    eligible = {
                        c["effect_key"]
                        for c in checks
                        if fixture.preferred(brief["id"], c)
                    }
                    local = rank_cases([case])[0]
                    entry = dict(
                        brief=brief["id"],
                        preferred_present=bool(eligible),
                        local=local["selected"],
                        local_correct=local["selected"] in eligible,
                        judgments=[],
                    )
                    record["briefs"].append(entry)
                    # Each distinct presentation is queried once. Paired work orders never share a request.
                    seeds = [args.order_seed]
                    initial_order = list(prepare(case, "T1", seeds[0])[2].values())
                    if len(initial_order) == 2:
                        for alternate in range(seeds[0] + 1, seeds[0] + 128):
                            if (
                                list(prepare(case, "T1", alternate)[2].values())
                                == initial_order[::-1]
                            ):
                                seeds.append(alternate)
                                break
                    for position, seed in enumerate(seeds):
                        _, content, aliases = prepare(case, "T1", seed)
                        key = sha256(
                            json.dumps(content, sort_keys=True).encode()
                        ).hexdigest()
                        job = jobs.setdefault(
                            key, dict(case=case, seed=seed, targets=[])
                        )
                        job["targets"].append(
                            (position, entry, eligible, aliases, local)
                        )

    def judge(item):
        key, job = item
        provider = DeepSeek(completion_budget=8192) if args.deepseek else None
        started = perf_counter()
        answer = rank_cases([job["case"]], provider, seed=job["seed"])[0]
        seconds = perf_counter() - started
        # Reused answers refer to display aliases. Resolve separately for each pool.
        aliases = prepare(job["case"], "T1", job["seed"])[2]
        selected_alias = next(
            (a for a, key in aliases.items() if key == answer["selected"]), None
        )
        return dict(
            request=key,
            seconds=seconds,
            source=answer["source"],
            raw_result=answer,
            selected_alias=selected_alias,
            display_order=list(aliases.values()),
            uses=len(job["targets"]),
        )

    # Results are kept in primary then reversed display order for every brief.
    with ThreadPoolExecutor(max_workers=3 if args.deepseek else 1) as pool:
        receipts = list(pool.map(judge, jobs.items()))
    for receipt in receipts:
        key = receipt["request"]
        answer = receipt["raw_result"]
        for position, entry, eligible, target_aliases, local in jobs[key]["targets"]:
            if answer["source"] in {"deepseek", "deepseek_abstain"}:
                selected = target_aliases.get(receipt["selected_alias"])
            else:
                selected = local["selected"]
            entry["judgments"].append(
                dict(
                    position=position,
                    request=key,
                    selected=selected,
                    source=answer["source"],
                    correct=selected in eligible,
                    reason=answer.get("reason"),
                )
            )
    for result in results:
        for brief in result["briefs"]:
            brief["judgments"].sort(key=lambda j: j["position"])
    report = dict(
        provider=FAMILY if args.deepseek else "offline",
        order_seed=args.order_seed,
        receipts=receipts,
        results=results,
    )
    write_json(
        args.folder
        / ("semantic-live.json" if args.deepseek else "semantic-local.json"),
        report,
    )
    print("Judgments:", dict(Counter(r["source"] for r in receipts)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--weights", type=Path, default=Path("out/workflow-decoder"))
    gen.add_argument("--draws", type=int, default=16)
    gen.add_argument("--max-steps", type=int, default=6)
    gen.add_argument("--seed", type=int, default=2903)
    score = commands.add_parser("rank")
    score.add_argument("--order-seed", type=int, default=259)
    score.add_argument(
        "--deepseek",
        action="store_true",
        help="Send the checked public-fixture proposals for ranking",
    )
    for sub in (gen, score):
        sub.add_argument("--folder", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "generate":
        if args.draws < 2 or args.max_steps <= 0:
            cli.error("Use at least two draws and a positive step budget")
        generate(args)
    else:
        rank(args)
