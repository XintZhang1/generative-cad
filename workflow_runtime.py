"""Offline inference for task- and kernel-conditioned CAD continuations."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import file_digest
from itertools import islice
import json
from pathlib import Path

import torch

from workflow_decoder import WorkflowDecoder


PAD, UNKNOWN, START, END = "<pad>", "<unknown>", "<predict>", "<end>"


def vocabulary(rows):
    counts = Counter(
        token for row in rows for key in ("context", "target") for token in row[key]
    )
    for row in rows:
        counts.update(row.get("rejected", []))
    reserved = [PAD, UNKNOWN, START, END]
    if any(token in counts for token in reserved):
        raise ValueError("Workflow data contains a reserved model token")
    return reserved + sorted(counts)


def project_context(tokens, budget, omit=()):
    kernel = tokens.index("KERNEL")
    history = tokens.index("HISTORY", kernel + 1)
    if not tokens or tokens[0] != "TASK":
        raise ValueError("Expected TASK, KERNEL and HISTORY sections")
    task_tokens = [] if "TASK" in omit else tokens[1:kernel]
    kernel_tokens = [] if "KERNEL" in omit else tokens[kernel + 1 : history]
    prefix = ["TASK", *task_tokens, "KERNEL", *kernel_tokens, "HISTORY"]
    if len(prefix) > budget:
        raise ValueError("Task and kernel observations exceed model context")
    keep = min(len(tokens) - history - 1, budget - len(prefix))
    return prefix + (tokens[-keep:] if keep else [])


def precision(device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


class WorkflowPredictor:
    def __init__(self, model, words, context, device, output_limit):
        self.model = model.eval()
        self.words = words
        self.lookup = {token: i for i, token in enumerate(words)}
        self.context = context
        self.device = torch.device(device)
        self.output_limit = output_limit

    @classmethod
    def load(cls, checkpoint, device="cpu", quantize=False):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data.get("format", "").startswith("workflow-decoder-dynamic-qint8/"):
            from workflow_int8 import restore_cpu

            if torch.device(device).type != "cpu":
                raise ValueError("Portable dynamic int8 inference requires CPU")
            return cls(
                restore_cpu(data),
                data["vocab"],
                data["architecture"]["context"],
                device,
                data["output_limit"],
            )
        model = WorkflowDecoder(vocab_size=len(data["vocab"]), **data["architecture"])
        model.load_state_dict(data["weights"])
        if quantize:
            if torch.device(device).type != "cpu":
                raise ValueError("Dynamic int8 inference requires CPU")
            model = torch.ao.quantization.quantize_dynamic(
                model.eval(), {torch.nn.Linear}, dtype=torch.qint8
            )
        return cls(
            model.to(device),
            data["vocab"],
            data["architecture"]["context"],
            device,
            data["output_limit"],
        )

    def prompt(self, tokens, omit=()):
        kept = project_context(tokens, self.context - self.output_limit, omit)
        return [self.lookup.get(t, self.lookup[UNKNOWN]) for t in kept] + [
            self.lookup[START]
        ]

    @torch.inference_mode()
    def batch(self, contexts, *, omit=(), temperature=0.0, seed=0):
        if not contexts:
            return []
        if temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        prompts = [self.prompt(c, omit) for c in contexts]
        lengths = torch.tensor([len(s) for s in prompts], device=self.device)
        width = int(lengths.max().item())
        tokens = torch.zeros(
            (len(prompts), width + self.output_limit),
            dtype=torch.long,
            device=self.device,
        )
        for idx, seq in enumerate(prompts):
            tokens[idx, : len(seq)] = torch.tensor(seq, device=self.device)
        indices = torch.arange(len(prompts), device=self.device)
        complete = torch.zeros(len(prompts), device=self.device, dtype=torch.bool)
        drawn = []
        generator = torch.Generator(device=self.device).manual_seed(seed)
        use_cache = len(set(map(len, prompts))) == 1
        with precision(self.device):
            for step in range(self.output_limit):
                if use_cache and step == 0:
                    logits, cache = self.model.prefill(tokens[:, :width])
                elif use_cache:
                    logits, cache = self.model.decode_step(drawn[-1][:, None], cache)
                else:
                    logits = self.model(tokens[:, : width + step])[indices, lengths - 1]
                logits = logits.float()
                logits[:, [self.lookup[t] for t in (PAD, UNKNOWN, START)]] = -torch.inf
                if temperature:
                    choice = torch.multinomial(
                        (logits / temperature).softmax(-1), 1, generator=generator
                    ).flatten()
                else:
                    choice = logits.argmax(-1)
                choice = torch.where(complete, self.lookup[END], choice)
                drawn.append(choice)
                tokens[indices, lengths] = choice
                lengths += 1
                complete |= choice == self.lookup[END]
                if complete.all().item():
                    break
        result = []
        for row in torch.stack(drawn, 1).tolist():
            ended = self.lookup[END] in row
            n = row.index(self.lookup[END]) if ended else len(row)
            result.append({"tokens": [self.words[i] for i in row[:n]], "ended": ended})
        return result

    def predict(self, context):
        """Return both the emitted tokens and whether this proposal reached END."""
        return self.batch([context])[0]

    def score_actions(self, context, actions):
        """Mean generated-token log probability including END under a shared prompt."""
        return self._candidate_scores(context, actions, with_states=False)[0]

    def score_actions_with_states(self, context, actions):
        """Return the same scores and the final action-token state for each valid candidate."""
        return self._candidate_scores(context, actions, with_states=True)

    @torch.inference_mode()
    def _candidate_scores(self, context, actions, *, with_states):
        states = [None] * len(actions) if with_states else None
        if not actions:
            return [], states
        prompt = self.prompt(context)
        result = [float("-inf")] * len(actions)
        eligible = [
            (i, [self.lookup[t] for t in action] + [self.lookup[END]])
            for i, action in enumerate(actions)
            if 0 < len(action) < self.output_limit
            and all(t in self.lookup for t in action)
        ]
        batch_size = min(32, max(1, 2048 // (len(prompt) + self.output_limit)))
        with precision(self.device):
            for begin in range(0, len(eligible), batch_size):
                group = eligible[begin : begin + batch_size]
                seqs = [torch.tensor(prompt + out[:-1]) for _, out in group]
                x = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(
                    self.device
                )
                if with_states:
                    hidden, _ = self.model._hidden(x)
                    scores = self.model.logits_from_hidden(x, hidden)
                    for idx, (original, out) in enumerate(group):
                        states[original] = hidden[idx, len(prompt) + len(out) - 2].clone()
                else:
                    scores = self.model(x)
                logits = scores[:, len(prompt) - 1 :].float().log_softmax(-1)
                for idx, (original, out) in enumerate(group):
                    result[original] = float(logits[idx, range(len(out)), out].mean())
        return result, states


def decode_queue(engine, requests, batch_size, *, length_window=0, temperature=0.0, seed=421):
    """Decode a bounded window and return (original request, prediction) in incoming order."""
    if batch_size < 1 or (length_window and length_window < batch_size):
        raise ValueError("Batch size must be positive; enabled lookahead must cover at least one batch")
    requests = iter(requests)
    batch_number = 0
    while window := list(islice(requests, length_window or batch_size)):
        if length_window:
            buckets = defaultdict(list)
            for index, (_, _, row) in enumerate(window):
                buckets[len(engine.prompt(row["context"]))].append(index)
            groups = buckets.values()
        else:
            groups = [range(len(window))]
        results = [None] * len(window)
        for group in groups:
            for offset in range(0, len(group), batch_size):
                indices = group[offset:offset + batch_size]
                contexts = [window[i][2]["context"] for i in indices]
                predictions = engine.batch(contexts, temperature=temperature, seed=seed + batch_number)
                for index, prediction in zip(indices, predictions, strict=True):
                    results[index] = prediction
                batch_number += 1
        yield from zip(window, results, strict=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument(
        "inputs", type=Path, help="JSONL with a symbolic context array per row"
    )
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--int8", action="store_true")
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--length-window", type=int, default=0,
                     help="Group equal effective prompt lengths inside this many queued requests; 0 keeps arrival batches")
    cli.add_argument("--samples", type=int, default=1)
    cli.add_argument("--temperature", type=float, default=0.0)
    cli.add_argument("--seed", type=int, default=421)
    cli.add_argument(
        "--feedback-db",
        type=Path,
        help="Record proposed actions in a local review ledger; rows also need domain and family",
    )
    cli.add_argument(
        "--share-synthetic",
        action="store_true",
        help="Queue known synthetic examples for a separately invoked teacher",
    )
    args = cli.parse_args()
    if min(args.samples, args.batch_size) <= 0:
        cli.error("samples and batch size must be positive")
    if args.length_window and args.length_window < args.batch_size:
        cli.error("an enabled --length-window must be at least --batch-size")
    if args.share_synthetic and not args.feedback_db:
        cli.error("Sharing requires a local feedback database")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    feedback = None
    if args.feedback_db:
        from workflow_feedback import FeedbackStore, kernel_version

        feedback = FeedbackStore(args.feedback_db)
        with args.checkpoint.open("rb") as stream:
            model_version = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            engine = WorkflowPredictor.load(stream, args.device, args.int8)
        kernel = kernel_version()
    else:
        engine = WorkflowPredictor.load(args.checkpoint, args.device, args.int8)
    def requests(stream):
        for row_number, line in enumerate(stream):
            request = json.loads(line)
            request.setdefault("split", "deployment")
            if feedback is not None and not all(
                request.get(k) for k in ("domain", "family", "context")
            ):
                raise ValueError(
                    "A logged inference requires a project family, domain and context"
                )
            for sample in range(args.samples):
                yield row_number, sample, request

    with args.inputs.open(encoding="utf8") as stream:
        for (row, sample, request), prediction in decode_queue(
            engine, requests(stream), args.batch_size, length_window=args.length_window,
            temperature=args.temperature, seed=args.seed,
        ):
            record = {"input": row, "sample": sample, **prediction}
            if feedback is not None:
                record["episode_id"] = feedback.record(
                    request, prediction["tokens"], model_version, kernel,
                    ended=prediction["ended"], share=args.share_synthetic,
                )
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
