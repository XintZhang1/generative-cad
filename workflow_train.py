"""Train a local workflow decoder on symbolic continuations and contrastive edits."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from time import perf_counter

import torch
from torch.nn import functional as F

from workflow_decoder import WorkflowDecoder
from workflow_runtime import END, START, UNKNOWN, precision, project_context, vocabulary


def read_rows(path):
    with Path(path).open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def encode_row(row, ids, context, output_limit):
    answer = row["target"] + [END]
    if not 1 < len(answer) <= output_limit:
        raise ValueError(f"Continuation outside configured output budget: {answer}")
    prefix = project_context(row["context"], context - output_limit) + [START]
    unknown = ids[UNKNOWN]
    chosen = [ids.get(t, unknown) for t in answer]
    preference = None
    if row.get("rejected"):
        other = row["rejected"] + [END]
        for i, (good, bad) in enumerate(zip(answer, other)):
            if good != bad:
                if good in ids and bad in ids:
                    preference = (len(prefix) - 1 + i, ids[good], ids[bad])
                break
    return (
        [ids.get(t, unknown) for t in prefix] + chosen[:-1],
        len(prefix) - 1,
        chosen,
        preference,
    )


def tensors(batch, device):
    max_length = max(len(s[0]) for s in batch)
    inputs = torch.zeros((len(batch), max_length), dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    preferences = []
    for i, (sequence, start, output, preference) in enumerate(batch):
        inputs[i, : len(sequence)] = torch.tensor(sequence)
        targets[i, start : start + len(output)] = torch.tensor(output)
        if preference:
            preferences.append((i, *preference))
    return (
        inputs.to(device),
        targets.to(device),
        torch.tensor(preferences, dtype=torch.long, device=device),
    )


def objective(model, batch, device, preference_weight):
    x, y, pairs = tensors(batch, device)
    with precision(device):
        logits = model(x)
        active = y != -100
        ce = F.cross_entropy(logits[active].float(), y[active])
        loss = ce
        if pairs.numel() and preference_weight:
            row, pos, good, bad = pairs.unbind(1)
            margin = logits[row, pos, good].float() - logits[row, pos, bad].float()
            loss = loss + preference_weight * F.softplus(-margin).mean()
    return loss, ce.detach()


class Sampler:
    def __init__(self, rows, encoded, rng, token_budget, max_batch):
        self.rng, self.token_budget, self.max_batch = rng, token_budget, max_batch
        self.groups = defaultdict(lambda: defaultdict(list))
        for row, sample in zip(rows, encoded):
            bucket = (len(sample[0]) - 1).bit_length()
            self.groups[row["domain"]][bucket].append(sample)

    def batch(self):
        domains = list(self.groups)
        if "public" in domains and len(domains) > 1:
            selected = (
                "public"
                if self.rng.random() < 0.45
                else self.rng.choice([d for d in domains if d != "public"])
            )
        else:
            selected = self.rng.choice(domains)
        groups = self.groups[selected]
        bucket = self.rng.choices(
            list(groups), weights=[len(v) for v in groups.values()]
        )[0]
        size = min(self.max_batch, max(1, self.token_budget // (2**bucket)))
        return selected, self.rng.choices(groups[bucket], k=size)


def validation_set(rows, limit, seed):
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row)
    rng = random.Random(seed)
    return {
        d: rng.sample(samples, min(limit, len(samples)))
        for d, samples in sorted(by_domain.items())
    }


@torch.inference_mode()
def validation(model, groups, device, max_batch, token_budget):
    model.eval()
    outcome = {}
    for domain, samples in groups.items():
        total_loss, total_tokens, correct, offset = 0.0, 0, 0, 0
        ordered = sorted(samples, key=lambda s: len(s[0]))
        while offset < len(ordered):
            stop = min(len(ordered), offset + max_batch)
            while (
                stop > offset + 1
                and len(ordered[stop - 1][0]) * (stop - offset) > token_budget
            ):
                stop -= 1
            batch = ordered[offset:stop]
            x, y, _ = tensors(batch, device)
            with precision(device):
                logits = model(x)
                mask = y != -100
                loss = F.cross_entropy(logits[mask].float(), y[mask], reduction="sum")
            pos = [s[1] for s in batch]
            rows = torch.arange(len(batch), device=device)
            correct += int((logits[rows, pos].argmax(-1) == y[rows, pos]).sum())
            total_loss += float(loss)
            total_tokens += int(mask.sum())
            offset = stop
        outcome[domain] = dict(
            ce=total_loss / total_tokens, first_correct=correct, rows=len(samples)
        )
    model.train()
    return outcome


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".next")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def check_project_holdouts(rows, feedback_rows):
    split_by_project = {}
    for row in rows:
        project, split = row["family"], row["split"]
        if split_by_project.setdefault(project, split) != split:
            raise ValueError(f"Project {project} crosses data splits")
    for row in feedback_rows:
        if split_by_project.get(row["family"]) in {"val", "test"}:
            raise ValueError(f"Feedback belongs to held-out project {row['family']}")


def train(args):
    if (
        args.steps <= 0
        or args.context <= args.output_limit
        or min(args.tokens, args.batch, args.check_every) <= 0
        or not 0 <= args.feedback_fraction <= 1
        or not 0 <= args.long_fraction <= 1
    ):
        raise ValueError("Invalid training budget")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "best.pt").exists():
        raise FileExistsError(
            "Choose a fresh output directory to preserve the previous checkpoint"
        )
    rows = read_rows(args.data)
    for path in args.extra_data:
        rows.extend(read_rows(path))
    feedback_rows = []
    if args.feedback:
        feedback_rows = read_rows(args.feedback)
        if any(
            r["split"] != "train"
            or not r.get("rejected")
            or not r.get("episode_id")
            or r.get("candidate_ended") is not True
            or r.get("checks", {}).get("chosen", {}).get("status") != "pass"
            or r.get("checks", {}).get("rejected", {}).get("status") != "fail"
            for r in feedback_rows
        ):
            raise ValueError(
                "Feedback requires train-only, replayed pairs with an explicitly completed proposal"
            )
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if not train_rows or not val_rows:
        raise ValueError("Training and independent validation rows required")
    check_project_holdouts(rows, feedback_rows)
    words = vocabulary(train_rows + (feedback_rows if args.feedback else []))
    if args.feedback and args.feedback_replay == "mixed":
        train_rows = train_rows + feedback_rows
    initial = (
        torch.load(args.init, map_location="cpu", weights_only=True)
        if args.init
        else None
    )
    if initial:
        previous_words = set(initial["vocab"])
        words = initial["vocab"] + [w for w in words if w not in previous_words]
    ids = {word: i for i, word in enumerate(words)}

    def encode(row):
        return encode_row(row, ids, args.context, args.output_limit)

    samples = [encode(r) for r in train_rows]
    val = {
        k: [encode(r) for r in v]
        for k, v in validation_set(val_rows, args.val_rows, args.seed).items()
    }
    rng = random.Random(args.seed)
    feedback_rng = random.Random(args.seed + 1)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and args.memory_mib:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory_mib * 2**20 / total), device
        )
    architecture = dict(
        width=args.width, layers=args.layers, heads=args.heads, context=args.context
    )
    if args.symbol_pointer or (initial and initial["architecture"].get("symbol_ids")):
        architecture["symbol_ids"] = [
            i for i, w in enumerate(words) if re.fullmatch(r"S[0-9]+", w)
        ]
    model = WorkflowDecoder(len(words), **architecture).to(device)
    if initial:
        for name in ("width", "heads", "layers"):
            if initial["architecture"][name] != architecture[name]:
                raise ValueError(f"Initial checkpoint has a different {name}")
        old = initial["weights"]
        if len(words) != len(initial["vocab"]):
            expanded = model.word.weight.detach().cpu().clone()
            expanded[: len(initial["vocab"])].copy_(old["word.weight"])
            old["word.weight"] = expanded
        missing, unexpected = model.load_state_dict(old, strict=False)
        if unexpected or any(
            not n.startswith("pointer.") or initial["architecture"].get("symbol_ids")
            for n in missing
        ):
            raise ValueError(
                "Initial checkpoint is incompatible with the inference network"
            )
        del initial, old
    model.gradient_checkpointing = args.checkpoint_grad
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        fused=device.type == "cuda",
    )
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA training recipe uses bf16 autocast")
    sampler = Sampler(train_rows, samples, rng, args.tokens, args.batch)
    long_groups = defaultdict(list)
    for sample in samples:
        length = len(sample[0])
        if length >= 2048:
            long_groups[(length - 1).bit_length()].append(sample)
    args_dict = json.loads(json.dumps(vars(args), default=str))
    report = dict(
        architecture=architecture,
        parameters=sum(p.numel() for p in model.parameters()),
        vocab=len(words),
        seed=args.seed,
        config=args_dict,
        corpus_sha256=sha256(args.data.read_bytes()).hexdigest(),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        train_rows=len(samples),
        validation_rows={k: len(v) for k, v in val.items()},
        history=[],
    )
    report["extra_sources"] = {
        str(path): sha256(path.read_bytes()).hexdigest() for path in args.extra_data
    }
    if args.init:
        report["init_sha256"] = sha256(args.init.read_bytes()).hexdigest()
    if args.feedback:
        report["feedback_sha256"] = sha256(args.feedback.read_bytes()).hexdigest()
        report["feedback_rows"] = len(feedback_rows)
        reviewed_samples = [encode(r) for r in feedback_rows]
        if args.feedback_replay == "paired":
            digest = sha256(json.dumps([architecture, words], sort_keys=True).encode())
            for name, tensor in model.state_dict().items():
                digest.update(name.encode())
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            report["starting_state_sha256"] = digest.hexdigest()
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "architecture",
                    "parameters",
                    "vocab",
                    "hardware",
                    "train_rows",
                )
            }
        ),
        flush=True,
    )
    running_ce, seen_examples, seen_tokens, seen_labels, max_seen = (
        0.0,
        Counter(),
        0,
        0,
        0,
    )
    best = float("inf")
    start = perf_counter()
    for step in range(1, args.steps + 1):
        if long_groups and rng.random() < args.long_fraction:
            domain = "long_history"
            batch = [rng.choice(long_groups[rng.choice(list(long_groups))])]
        elif (
            args.feedback
            and args.feedback_replay == "mixed"
            and reviewed_samples
            and rng.random() < args.feedback_fraction
        ):
            domain = "verified_feedback"
            longest = max(len(s[0]) for s in reviewed_samples)
            batch = rng.choices(
                reviewed_samples, k=min(args.batch, max(1, args.tokens // longest))
            )
        else:
            domain, batch = sampler.batch()
        if (
            args.feedback
            and args.feedback_replay == "paired"
            and reviewed_samples
            and feedback_rng.random() < args.feedback_fraction
        ):
            domain = "verified_feedback"
            longest = max(len(s[0]) for s in reviewed_samples)
            batch = feedback_rng.choices(
                reviewed_samples, k=min(len(batch), max(1, args.tokens // longest))
            )
        warmup = max(1, min(args.steps // 10, 60))
        factor = min(1.0, step / warmup) * (
            0.2
            + 0.8
            * (
                1
                + math.cos(
                    math.pi * max(0, step - warmup) / max(1, args.steps - warmup)
                )
            )
            / 2
        )
        for group in optimizer.param_groups:
            group["lr"] = args.lr * factor
        optimizer.zero_grad(set_to_none=True)
        loss, ce = objective(model, batch, device, args.preference_weight)
        if not torch.isfinite(loss).item():
            raise ArithmeticError(f"Nonfinite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        optimizer.step()
        running_ce += float(ce)
        seen_examples[domain] += len(batch)
        seen_tokens += sum(len(s[0]) for s in batch)
        seen_labels += sum(len(s[2]) for s in batch)
        max_seen = max(max_seen, max(len(s[0]) for s in batch))
        if step % args.check_every == 0 or step == args.steps:
            val_result = validation(model, val, device, args.batch, args.tokens)
            score = sum(v["ce"] for v in val_result.values()) / len(val_result)
            epoch = dict(
                step=step,
                elapsed_s=round(perf_counter() - start, 2),
                validation_macro_ce=score,
                validation=val_result,
                train_ce_since_check=running_ce / ((step - 1) % args.check_every + 1),
            )
            running_ce = 0.0
            report["history"].append(epoch)
            if score < best:
                state = {
                    name: val.detach().cpu().half()
                    if val.is_floating_point()
                    else val.cpu()
                    for name, val in model.state_dict().items()
                }
                artifact = dict(
                    schema="symbolic-workflow/1",
                    vocab=words,
                    architecture=architecture,
                    weights=state,
                    output_limit=args.output_limit,
                    selected_step=step,
                    corpus_sha256=report["corpus_sha256"],
                )
                tmp = args.out / "best.pt.next"
                torch.save(artifact, tmp)
                tmp.replace(args.out / "best.pt")
                best = score
                report["best_step"] = step
            report.update(
                examples_seen=dict(seen_examples),
                actual_input_tokens=seen_tokens,
                supervised_output_tokens=seen_labels,
                longest_training_sequence=max_seen,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20
                if device.type == "cuda"
                else None,
            )
            write_json(args.out / "training.json", report)
            print(
                json.dumps(
                    {
                        "step": step,
                        "validation_macro_ce": round(score, 4),
                        "elapsed_s": epoch["elapsed_s"],
                        "max_sequence": max_seen,
                    }
                ),
                flush=True,
            )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument(
        "--extra-data",
        type=Path,
        action="append",
        default=[],
        help="Additional family-disjoint workflow data",
    )
    cli.add_argument(
        "--init",
        type=Path,
        help="Continue from a compatible model, reinitializing the optimizer",
    )
    cli.add_argument(
        "--feedback", type=Path, help="Verified training-only preference export"
    )
    cli.add_argument("--feedback-fraction", type=float, default=0.2)
    cli.add_argument(
        "--feedback-replay",
        choices=["paired", "mixed"],
        default="paired",
        help="Independent batch replacement stream or joint sampling",
    )
    cli.add_argument(
        "--long-fraction",
        type=float,
        default=0.0,
        help="Fraction of updates sampling a genuine 2K+ history; balance length bands",
    )
    cli.add_argument(
        "--symbol-pointer",
        action="store_true",
        help="Learn to copy opaque source symbols using causal hidden states",
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--width", type=int, required=True)
    cli.add_argument("--layers", type=int, required=True)
    cli.add_argument("--heads", type=int, required=True)
    cli.add_argument("--context", type=int, required=True)
    cli.add_argument(
        "--tokens",
        type=int,
        default=1536,
        help="Padded token budget per step; a single longer sequence remains intact",
    )
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--check-every", type=int, default=100)
    cli.add_argument("--val-rows", type=int, default=48)
    cli.add_argument("--output-limit", type=int, default=24)
    cli.add_argument("--seed", type=int, default=421)
    cli.add_argument("--lr", type=float, default=0.00035)
    cli.add_argument("--preference-weight", type=float, default=0.15)
    cli.add_argument("--checkpoint-grad", action="store_true")
    cli.add_argument("--device", default="cuda")
    cli.add_argument(
        "--memory-mib",
        type=int,
        default=0,
        help="Optional cap on the CUDA caching allocator",
    )
    train(cli.parse_args())
