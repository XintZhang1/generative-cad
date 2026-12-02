"""Evaluate frozen local CAD proposals, information ablations and batch serving."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from cad_sequence import vocabulary as public_operations
from workflow_runtime import WorkflowPredictor, precision
from workflow_train import write_json


def read_hashed_rows(path):
    payload = path.read_bytes()
    return [json.loads(line) for line in BytesIO(payload) if line.strip()], sha256(payload).hexdigest()


def prefix_id(row):
    """Identify the observed input and its source position independently of target and row order."""
    identity = [
        row["split"], row["domain"], row["family"], row.get("source"), row.get("source_id"),
        row.get("id"), row.get("prefix_length"), row.get("timeline_position"), row["context"],
    ]
    encoded = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    return "workflow-prefix-v1/" + sha256(encoded).hexdigest()


def rate(n, denominator):
    return {
        "correct": n,
        "total": denominator,
        "fraction": n / denominator if denominator else None,
    }


def selected_tests(rows, budget, seed):
    eligible = defaultdict(list)
    for row in rows:
        if row["split"] == "test" and (
            row["domain"] != "public" or row.get("audit_public")
        ):
            eligible[row["domain"]].append(row)
    rng = random.Random(seed)
    return {
        k: v if k == "public" else rng.sample(v, min(budget, len(v)))
        for k, v in sorted(eligible.items())
    }


def batches(rows, batch_size, token_budget):
    ordered = sorted(rows, key=lambda r: len(r["context"]))
    pending = []
    for row in ordered:
        if pending and (
            len(pending) >= batch_size
            or (len(pending) + 1) * (len(row["context"]) + 32) > token_budget
        ):
            yield pending
            pending = []
        pending.append(row)
    if pending:
        yield pending


@torch.inference_mode()
def rank_public(engine, rows, batch_size, token_budget):
    operations = [
        f"OP.{k}"
        for k in [*public_operations(), "FINISH"]
        if f"OP.{k}" in engine.lookup
    ]
    columns = [engine.lookup[k] for k in operations]
    hits = Counter()
    for batch in batches(rows, batch_size, token_budget):
        prompts = [engine.prompt(row["context"]) for row in batch]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq) for seq in prompts], batch_first=True
        ).to(engine.device)
        with precision(engine.device):
            logits = engine.model(x)[
                torch.arange(len(batch), device=engine.device),
                [len(s) - 1 for s in prompts],
            ]
        top = logits[:, columns].topk(3, dim=1).indices.tolist()
        for row, ranking in zip(batch, top):
            names = [operations[i] for i in ranking]
            label = row["target"][0]
            hits["top1"] += label == names[0]
            hits["top3"] += label in names
            hits["outside_trained_operations"] += label not in operations
    return {
        **hits,
        "rows": len(rows),
        "vocabulary": "current public CAD operation names represented in the checkpoint, plus FINISH; absent targets count as misses",
    }


def measure_domain(engine, rows, omit, batch_size, token_budget):
    op = exact = ended = linked = linked_total = 0
    outputs = []
    seen = set()
    for batch in batches(rows, batch_size, token_budget):
        predictions = engine.batch([r["context"] for r in batch], omit=omit)
        for row, result in zip(batch, predictions, strict=True):
            key = prefix_id(row)
            if key in seen:
                raise ValueError(f"Duplicate evaluation prefix {key}")
            seen.add(key)
            candidate = result["tokens"]
            target = row["target"]
            equal = candidate == target and result["ended"]
            op += candidate[:1] == target[:1]
            exact += equal
            ended += result["ended"]
            if len(target) > 1:
                linked_total += 1
                linked += equal
            outputs.append(
                {
                    "id": row.get("id"),
                    "prefix_id": key,
                    "source_id": row.get("source_id"),
                    "prefix_length": row.get("prefix_length"),
                    "family": row["family"],
                    "expected": target,
                    "model": candidate,
                    "ended": result["ended"],
                }
            )
    return {
        "operation": rate(op, len(rows)),
        "whole_action_including_end": rate(exact, len(rows)),
        "multi_token_action_exact": rate(linked, linked_total),
        "terminated": ended,
    }, outputs


def benchmark(engine, contexts, seed, batch_sizes, repeats):
    device = engine.device
    rows = []
    for size in batch_sizes:
        measurements = []
        generated = 0
        unique = []
        complete = 0
        engine.batch([contexts[0]] * size, temperature=0.7, seed=seed)
        for i in range(repeats):
            prefix = contexts[i % len(contexts)]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            results = engine.batch([prefix] * size, temperature=0.7, seed=seed + i)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            measurements.append(perf_counter() - start)
            generated += sum(len(row["tokens"]) for row in results)
            complete += sum(row["ended"] for row in results)
            unique.append(len({tuple(row["tokens"]) for row in results}))
        total = sum(measurements)
        rows.append(
            dict(
                batch=size,
                trials=repeats,
                candidates_per_second=size * repeats / total,
                output_tokens_per_second=generated / total,
                median_batch_latency_ms=1000 * median(measurements),
                finished=complete,
                mean_distinct_per_batch=sum(unique) / repeats,
            )
        )
    return {
        "device": str(device),
        "threads": torch.get_num_threads(),
        "sampling_temperature": 0.7,
        "timings": rows,
        "scope": "Warm generation of alternatives for the same symbolic prefix; excludes checkpoint loading and native CAD execution.",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--int8", action="store_true")
    cli.add_argument("--per-domain", type=int, default=96)
    cli.add_argument("--batch", type=int, default=12)
    cli.add_argument("--tokens", type=int, default=2400)
    cli.add_argument("--seed", type=int, default=926)
    cli.add_argument("--repeats", type=int, default=7)
    cli.add_argument("--bench-only", action="store_true")
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with BytesIO(args.checkpoint.read_bytes()) as checkpoint:
        checkpoint_hash = sha256(checkpoint.getbuffer()).hexdigest()
        engine = WorkflowPredictor.load(checkpoint, args.device, args.int8)
    rows, corpus_hash = read_hashed_rows(args.data)
    selected = selected_tests(rows, args.per_domain, args.seed)
    del rows
    candidates = [
        r["context"]
        for key in ("penetration", "assembly", "cae_prep")
        for r in selected.get(key, [])
        if len(r["target"]) > 1
    ]
    random.Random(args.seed).shuffle(candidates)
    report = {
        "checkpoint_sha256": checkpoint_hash,
        "corpus_sha256": corpus_hash,
        "quantization": "CPU dynamic int8 Linear" if any(
            isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
            for layer in engine.model.modules()
        ) else "none",
        "device": args.device,
        "seed": args.seed,
        "prediction_identity": "workflow-prefix-v1",
        "batch_size": args.batch,
        "token_budget": args.tokens,
        "held_out_counts": {k: len(v) for k, v in selected.items()},
    }
    if not args.bench_only:
        report["public_operation_ranking"] = rank_public(
            engine, selected["public"], args.batch, args.tokens
        )
        report["domains"] = {}
        with BytesIO() as stream:
            for domain, rows in selected.items():
                results = {}
                omissions = [("full", ())]
                if domain not in ("public", "fusion"):
                    omissions += [
                        ("omit_task", ("TASK",)),
                        ("omit_kernel", ("KERNEL",)),
                    ]
                for name, omit in omissions:
                    results[name], detail = measure_domain(
                        engine, rows, omit, args.batch, args.tokens
                    )
                    for item in detail:
                        stream.write((
                            json.dumps(
                                {"domain": domain, "condition": name, "corpus_sha256": corpus_hash,
                                 "checkpoint_sha256": checkpoint_hash, **item},
                                ensure_ascii=False,
                            )
                            + "\n"
                        ).encode("utf8"))
                report["domains"][domain] = results
                print(domain, json.dumps(results["full"]), flush=True)
            predictions = stream.getvalue()
        report["predictions_sha256"] = sha256(predictions).hexdigest()
        with TemporaryDirectory(dir=args.out) as temp:
            staged = Path(temp) / "predictions.jsonl"
            staged.write_bytes(predictions)
            staged.replace(args.out / staged.name)
        if args.native:
            from workflow_native_eval import evaluate, inference_metadata

            report["native"] = evaluate(
                engine.batch,
                sample_batch=engine.batch,
                score_actions=engine.score_actions,
            )
            report["native"].update(inference_metadata(engine, sampled=True, typed_beam=True))
            write_json(args.out / "native.json", report["native"])
    report["speed"] = benchmark(
        engine, candidates[: args.repeats], args.seed, [1, 8, 16], args.repeats
    )
    write_json(args.out / "report.json", report)
    print(json.dumps(report["speed"]), flush=True)


if __name__ == "__main__":
    main()
