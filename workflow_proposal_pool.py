"""Sample several local next actions for one CAD prefix and measure their diversity."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import torch

from workflow_evaluate import hashed_rows, prefix_id
from workflow_runtime import WorkflowPredictor


DEFAULT_TEMPERATURES = (0.7, 1.0, 1.4)
DOMAINS = ("public", "fusion", "penetration", "assembly", "cae_prep")


def canonical_action(tokens):
    """Keep object IDs and operand order except for the two length addends of a bore."""
    if (
        len(tokens) == 4
        and tuple(tokens[:2]) == ("OP.derive_bore", "REL.sum")
        and all(re.fullmatch(r"S[0-9]+", token) for token in tokens[2:])
    ):
        return (*tokens[:2], *sorted(tokens[2:]))
    return tuple(tokens)


def validate_sampling(draws, temperatures, batch_size):
    if min(draws, batch_size) < 1 or (draws > 1 and not temperatures):
        raise ValueError(
            "Need a positive draw budget, batch size and temperatures for sampling"
        )
    if any(not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("Sampling temperatures must be positive and finite")


def generate_pool(
    engine,
    context,
    *,
    draws=16,
    temperatures=DEFAULT_TEMPERATURES,
    seed=421,
    batch_size=8,
):
    """Greedy first, then equal allocation across temperatures with earlier bands taking any remainder."""
    validate_sampling(draws, temperatures, batch_size)
    schedule = [(0.0, 1)]
    if temperatures:
        quotient, remainder = divmod(draws - 1, len(temperatures))
        schedule.extend(
            (t, quotient + (i < remainder)) for i, t in enumerate(temperatures)
        )

    packets = []
    candidates = {}
    for temperature, count in schedule:
        for offset in range(0, count, batch_size):
            n = min(batch_size, count - offset)
            batch_seed = seed + len(packets)
            proposals = engine.batch(
                [context] * n, temperature=temperature, seed=batch_seed
            )
            if len(proposals) != n:
                raise RuntimeError(
                    "Decoder output count differs from the requested batch"
                )
            for batch_index, proposal in enumerate(proposals):
                index = len(packets)
                tokens = proposal["tokens"]
                packets.append(
                    {
                        **proposal,
                        "temperature": temperature,
                        "seed": batch_seed,
                        "batch_index": batch_index,
                    }
                )
                if (
                    proposal["ended"] is not True
                    or not tokens
                    or not tokens[0].startswith("OP.")
                ):
                    continue
                key = canonical_action(tokens)
                candidate = candidates.setdefault(
                    key,
                    {
                        "tokens": tokens,
                        "count": 0,
                        "first_draw": index,
                        "draw_indices": [],
                    },
                )
                candidate["count"] += 1
                candidate["draw_indices"].append(index)
    return {"packets": packets, "candidates": list(candidates.values())}


def select_cases(corpus, per_domain, seed):
    # One randomly selected prefix per family. The target is not used during selection.
    groups = defaultdict(lambda: defaultdict(list))
    digest = sha256()
    for row in hashed_rows(corpus, digest):
        domain = row["domain"]
        if (
            domain in DOMAINS
            and row["split"] == "test"
            and (domain != "public" or row.get("audit_public"))
        ):
            groups[domain][row["family"]].append(row)
    chosen = []
    for domain in DOMAINS:
        families = groups[domain]
        rng = random.Random(f"{seed}/{domain}")
        if len(families) < per_domain:
            raise ValueError(f"Only {len(families)} held-out families for {domain}")
        for family in rng.sample(sorted(families), per_domain):
            chosen.append(rng.choice(sorted(families[family], key=prefix_id)))
    return chosen, digest.hexdigest()


def counts(pool, target):
    packets = pool["packets"]
    completed = [
        p["tokens"]
        for p in packets
        if p["ended"] and p["tokens"] and p["tokens"][0].startswith("OP.")
    ]
    keys = {canonical_action(action) for action in completed}
    expected = canonical_action(target)
    return dict(
        draws=len(packets),
        emitted_end=sum(p["ended"] for p in packets),
        completed_op_draws=len(completed),
        unique_token_actions=len(set(map(tuple, completed))),
        canonical_actions=len(keys),
        operation_types=len({a[0] for a in completed}),
        greedy_reference_match=int(
            packets[0]["ended"] and canonical_action(packets[0]["tokens"]) == expected
        ),
        reference_in_pool=int(expected in keys),
    )


def summarize(rows):
    total = Counter()
    for row in rows:
        total.update(row["counts"])
    seconds = sum(row["decode_seconds"] for row in rows)
    latencies = sorted(row["decode_seconds"] for row in rows)
    return dict(
        prefixes=len(rows),
        **total,
        decode_seconds=seconds,
        p50_pool_seconds=median(latencies),
        p95_pool_seconds=latencies[math.ceil(len(rows) * 0.95) - 1],
        completed_op_draws_per_second=total["completed_op_draws"] / seconds,
        canonical_actions_per_second=total["canonical_actions"] / seconds,
        prefixes_with_multiple_canonical=sum(
            r["counts"]["canonical_actions"] >= 2 for r in rows
        ),
    )


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def audit_completed_pools(folder):
    """Evaluate frozen synthetic candidates after generation. These checks may use reference labels."""
    from workflow_feedback import (
        PROJECT_GRAMMAR,
        assess,
        kernel_version,
        project_action,
    )

    study = json.loads((folder / "sampling.json").read_bytes())
    results = {}
    for name, model in study["models"].items():
        digest = sha256()
        by_domain = defaultdict(Counter)
        for row in hashed_rows(folder / f"{name}-pools.jsonl", digest):
            domain = row["domain"]
            if domain not in PROJECT_GRAMMAR:
                continue
            domain_counts = by_domain[domain]
            domain_counts["prefixes"] += 1
            passing = 0
            for candidate in row["candidates"]:
                tokens = candidate["tokens"]
                domain_counts["distinct"] += 1
                if not project_action(tokens, domain):
                    domain_counts["grammar_rejected"] += 1
                    continue
                domain_counts["typed_distinct"] += 1
                verdict = assess(
                    {
                        "family": row["family"],
                        "split": "test",
                        "domain": domain,
                        "context": row["context"],
                    },
                    tokens,
                )
                domain_counts[verdict["status"]] += 1
                if verdict["status"] == "pass":
                    domain_counts[verdict["method"]] += 1
                    passing += 1
            domain_counts["prefixes_with_pass"] += int(passing > 0)
            domain_counts["prefixes_with_multiple_passes"] += int(passing > 1)
        if digest.hexdigest() != model["pools_sha256"]:
            raise ValueError(f"Pool bytes differ from {name} sampling report")
        results[name] = dict(by_domain)
    audit = {
        "verifier": kernel_version(),
        "models": results,
        "scope": "Synthetic family stage-contract checks; supported passage bindings replay on an OCCT calibration plate. "
        "Alternatives left unverified can be feasible. Label-aware checks are withheld from the reranker.",
    }
    (folder / "validity.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    return audit


def benchmark(args):
    if args.per_domain < 1:
        raise ValueError("Choose at least one family per domain")
    validate_sampling(args.draws, args.temperatures, args.batch_size)
    args.out.mkdir(parents=True, exist_ok=False)
    cases, corpus_sha = select_cases(args.corpus, args.per_domain, args.seed)
    report = dict(
        corpus_sha256=corpus_sha,
        seed=args.seed,
        draws=args.draws,
        temperatures=args.temperatures,
        batch_size=args.batch_size,
        device=args.device,
        device_name=torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda")
        else "cpu",
        torch_version=str(torch.__version__),
        elapsed_scope="Warm generation and deduplication per prefix; excludes model load, disk IO, verification and ranking.",
        interpretation="Canonical distinct operations per prefix are an upper bound on distinct feasible outcomes. Reference coverage tests agreement with one recorded continuation. Public examples predict operation names only.",
        models={},
    )
    for name, checkpoint in (("compact", args.compact), ("large", args.large)):
        with checkpoint.open("rb") as stream:
            sha = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            engine = WorkflowPredictor.load(stream, args.device)
        generate_pool(
            engine,
            cases[0]["context"],
            draws=args.draws,
            temperatures=args.temperatures,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        records = []
        path = args.out / f"{name}-pools.jsonl"
        with path.open("w", encoding="utf8") as stream:
            for index, row in enumerate(cases):
                synchronize(args.device)
                start = perf_counter()
                pool = generate_pool(
                    engine,
                    row["context"],
                    draws=args.draws,
                    temperatures=args.temperatures,
                    batch_size=args.batch_size,
                    seed=args.seed + index * args.draws,
                )
                synchronize(args.device)
                elapsed = perf_counter() - start
                measured = dict(
                    counts=counts(pool, row["target"]),
                    decode_seconds=elapsed,
                    domain=row["domain"],
                )
                records.append(measured)
                record = dict(
                    prefix_id=prefix_id(row),
                    checkpoint_sha256=sha,
                    family=row["family"],
                    context=row["context"],
                    target=row["target"],
                    **measured,
                    **pool,
                )
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        with path.open("rb") as stream:
            pool_hash = file_digest(stream, "sha256").hexdigest()
        report["models"][name] = dict(
            checkpoint_sha256=sha,
            pools_sha256=pool_hash,
            overall=summarize(records),
            domains={
                domain: summarize([r for r in records if r["domain"] == domain])
                for domain in DOMAINS
            },
        )
        print(name, report["models"][name]["overall"], flush=True)
        del engine
    with (args.out / "sampling.json").open("w", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    base = Path("out/workflow-decoder")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, default=base / "workflow_rows.jsonl")
    cli.add_argument("--compact", type=Path, default=base / "compact/best.pt")
    cli.add_argument("--large", type=Path, default=base / "large-pointer/best.pt")
    cli.add_argument(
        "--out",
        type=Path,
        default=Path("out/workflow-diversity"),
        help="New directory for generation; choose a fresh path for each run. With --audit-pools, use an existing study. Default: %(default)s",
    )
    cli.add_argument("--seed", type=int, default=421)
    cli.add_argument("--draws", type=int, default=16)
    cli.add_argument(
        "--temperatures", type=float, nargs="+", default=list(DEFAULT_TEMPERATURES)
    )
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--per-domain", type=int, default=24)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument(
        "--audit-pools",
        action="store_true",
        help="Run synthetic stage and calibration checks on an existing study",
    )
    args = cli.parse_args()
    if args.audit_pools:
        audit_completed_pools(args.out)
    else:
        benchmark(args)
