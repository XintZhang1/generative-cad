"""Compare dense and restricted output heads on the same CPU, weights and reference masks."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from cad_cpu_decode import decode, restricted_scores
from cad_ref_compiler import ReferenceCompiler
from workflow_evaluate import hashed_rows
from workflow_runtime import WorkflowPredictor


def sample(root, corpus):
    rows = defaultdict(dict)
    digest = sha256()
    for r in hashed_rows(corpus, digest):
        if r["split"] == "test" and r["domain"] in (
            "penetration",
            "assembly",
            "cae_prep",
        ):
            rows[r["domain"]].setdefault(r["family"], []).append(r["context"])
    rng = random.Random(473)
    cases = []
    for domain, families in sorted(rows.items()):
        for family in rng.sample(sorted(families), 12):
            cases.append((domain, rng.choice(families[family])))
    inputs = (root / "examples/workflow_kcs_requests.jsonl").read_bytes()
    cases.extend(
        ("public_kcs", json.loads(line)["context"])
        for line in inputs.splitlines()
        if line.strip()
    )
    return cases, digest.hexdigest(), sha256(inputs).hexdigest()


@torch.inference_mode()
def micro(engine, contexts, iterations):
    model = engine.model
    pointer = model.pointer
    allowed = pointer.symbol_ids[[0, 3, 5]]
    errors = []
    timing = defaultdict(list)
    rng = random.Random(615)
    for ctx in contexts:
        prompt = torch.tensor([engine.prompt(ctx)])
        _, cache = model.prefill(prompt)
        last = torch.tensor([[engine.lookup["OP.locate_crossing"]]])
        hidden, bank, _ = model.advance(last, cache)
        coordinates = torch.zeros((1, 2), dtype=torch.long)

        def dense():
            logits = F.linear(hidden, model.word.weight)
            return pointer.adjust(logits, hidden, bank, coordinates)[:, 0].index_select(
                1, allowed
            )

        def sparse():
            return restricted_scores(model, hidden, bank, allowed)

        a, b = dense(), sparse()
        torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)
        if a.argmax().item() != b.argmax().item():
            raise AssertionError("Reference choice changed")
        errors.append((a - b).abs().max().item())
        methods = ["dense", "sparse"]
        functions = {"dense": dense, "sparse": sparse}
        for _ in range(3):
            rng.shuffle(methods)
            for name in methods:
                start = perf_counter_ns()
                for _ in range(iterations):
                    functions[name]()
                timing[name].append((perf_counter_ns() - start) / iterations / 1000)
    us = {k: median(v) for k, v in timing.items()}
    return dict(
        candidate_count=len(allowed),
        global_vocab=len(engine.words),
        sample_hidden_states=len(contexts),
        max_absolute_score_error=max(errors),
        greedy_matches=len(errors),
        median_us=us,
        speedup=us["dense"] / us["sparse"],
    )


def run(args):
    if min(args.threads, args.trials, args.iterations) <= 0:
        raise ValueError("Thread, trial and iteration counts must be positive")
    torch.set_num_threads(args.threads)
    with args.checkpoint.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        engine = WorkflowPredictor.load(handle, device="cpu")
    if not any(
        isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
        for m in engine.model.modules()
    ):
        raise ValueError("Use the CPU QINT8 checkpoint")
    root = Path(__file__).resolve().parent
    rows, corpus_hash, kcs_hash = sample(root, args.corpus)
    timings = defaultdict(list)
    table = []
    rng = random.Random(728)
    for domain, context in rows:
        compiler = ReferenceCompiler(context)
        plain = engine.predict(context)
        dense = decode(engine, context, compiler)
        sparse = decode(engine, context, compiler, sparse=True)
        if dense != sparse:
            raise AssertionError("Dense and sparse decoders produced different packets")
        choice_matches = sum(
            decode(engine, context, compiler, temperature=1.0, seed=seed)
            == decode(
                engine, context, compiler, temperature=1.0, seed=seed, sparse=True
            )
            for seed in (231, 413)
        )
        if choice_matches != 2:
            raise AssertionError("Seeded sampling changed for a probe context")
        table.append(
            dict(
                domain=domain,
                context_sha256=sha256(json.dumps(context).encode()).hexdigest(),
                unmasked_tokens=plain["tokens"],
                unmasked_ended=plain["ended"],
                dense=sparse,
                stochastic_matches=choice_matches,
            )
        )
    methods = ["dense", "sparse"]
    for _ in range(args.trials):
        elapsed = Counter()
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            context = rows[i][1]
            compiler = ReferenceCompiler(context)
            rng.shuffle(methods)
            for method in methods:
                start = perf_counter_ns()
                decode(engine, context, compiler, sparse=method == "sparse")
                elapsed[method] += perf_counter_ns() - start
        for method, ns in elapsed.items():
            timings[method].append(ns / 1e9)
    profile_cases = [row[1] for row in rows[:6]]
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profiler:
        for context in profile_cases:
            decode(engine, context, ReferenceCompiler(context), sparse=True)
    top = sorted(
        profiler.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True
    )[:8]
    summary = dict(
        threads=args.threads,
        trials=args.trials,
        torch_version=str(torch.__version__),
        processor=platform.processor(),
        checkpoint_sha256=digest,
        corpus_sha256=corpus_hash,
        kcs_inputs_sha256=kcs_hash,
        scope="Single-request warm CPU INT8 greedy decode including masks, prefill, KV and Python return. Alternating dense/sparse order by seeded draw. Excludes input verification, compiler creation, kernel replay, model load and remote calls.",
        cases=len(rows),
        case_domains=dict(Counter(x[0] for x in rows)),
        greedy_packet_matches=len(rows),
        stochastic_packet_matches=len(rows) * 2,
        masked_steps=sum(r["dense"]["masked_steps"] for r in table),
        singleton_steps=sum(r["dense"]["singleton_steps"] for r in table),
        greedy_trials_seconds=timings,
        greedy_aggregate_requests_per_second={
            k: len(rows) / median(v) for k, v in timings.items()
        },
        greedy_end_to_end_speedup=median(timings["dense"]) / median(timings["sparse"]),
        micro_head=micro(engine, profile_cases, args.iterations),
        profiler_self_cpu_top_us={e.key: e.self_cpu_time_total for e in top},
        per_case=table,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("per_case", "scope")},
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    p.add_argument(
        "--corpus", type=Path, default=Path("out/workflow-decoder/workflow_rows.jsonl")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--trials", type=int, default=7)
    p.add_argument("--iterations", type=int, default=100)
    run(p.parse_args())
