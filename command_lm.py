"""GPT-2-style decoder-only CAD language model. Its only input is a discrete token ID."""

import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fusion import SYMBOLS
from prepare import ROOT, read_lines, write_json
from symbolic import empty_doc, instantiate, language


MODELS = Path(os.environ.get("CAD_MODEL_DIR", ROOT / "models"))
CONTEXT, WIDTH, HEADS, LAYERS = 256, 96, 4, 4


def device_for_run():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(approximate="tanh"), nn.Linear(4 * WIDTH, WIDTH)
        )

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(b, n, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, WIDTH))
        return x + self.mlp(self.ln2(x))


class CommandGPT(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.vocab = list(vocabulary)
        self.lookup = {token: i for i, token in enumerate(vocabulary)}
        self.word = nn.Embedding(len(vocabulary), WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(WIDTH)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def ids(self, tokens):
        return [self.lookup.get(t, 1) for t in tokens]

    def forward(self, tokens, kernel_embedding=None):
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.word(tokens) + self.position(pos)
        if kernel_embedding is not None:
            last = tokens.ne(0).sum(1) - 1
            x = x + (pos[None, :] == last[:, None])[:, :, None] * kernel_embedding[:, None, :]
        return F.linear(self.norm(self.blocks(x)), self.word.weight)

    @torch.inference_mode()
    def rank(self, prefix, alternatives):
        # Exact autoregressive log probability of each admissible full command.
        seqs = [self.ids(c) for c in alternatives]
        longest = max(len(c) for c in seqs)
        prefix = self.ids(prefix[-(CONTEXT - longest) :])
        batch = np.zeros((len(seqs), len(prefix) + longest - 1), dtype=np.int64)
        ids = np.zeros((len(seqs), longest), dtype=np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        for i, c in enumerate(seqs):
            s = prefix + c[:-1]
            batch[i, : len(s)] = s
            ids[i, : len(c)] = c
            mask[i, : len(c)] = True
        device = self.word.weight.device
        logits = self(torch.as_tensor(batch, device=device))[:, len(prefix) - 1 :]
        scores = logits.log_softmax(-1).gather(2, torch.as_tensor(ids, device=device)[:, :, None]).squeeze(-1)
        likelihood = (scores * torch.as_tensor(mask, device=device)).sum(1).softmax(0).cpu().tolist()
        return sorted(zip(alternatives, likelihood), key=lambda p: -p[1])


def local_programs():
    """Authored symbolic fixtures. No metric values or synthetic family labels enter the LM."""
    rng = random.Random(108)
    recipes = [
        ["FOUR", "BOSS", "BORE"],
        ["BOSS", "BORE", "FOUR"],
        ["PAIR", "POCKET"],
        ["POCKET", "FOUR"],
        ["BOSS", "BORE"],
        ["PAIR"],
        ["HOLE", "POCKET"],
    ]
    rows = []
    for i in range(420):
        doc = empty_doc()
        ops = [{"op": "plate", "id": "base", "length": "$L", "width": "$W", "thickness": "$T"}]
        for kind in recipes[i % len(recipes)]:
            if kind in ("PAIR", "FOUR"):
                cmd = (kind, "CIRCLE", "MIRROR_X" if kind == "PAIR" else "MIRROR_XY", "R_SHARED", "END_OP")
            elif kind == "BOSS":
                cmd = (
                    kind,
                    "CIRCLE",
                    "CENTER" if rng.random() < 0.93 else "FREE_XY",
                    "R_FREE",
                    "HEIGHT_EQ_PLATE" if rng.random() < 0.83 else "H_FREE",
                    "END_OP",
                )
            elif kind == "BORE":
                cmd = (
                    kind,
                    "CIRCLE",
                    "COAXIAL_LAST",
                    "HALF_PARENT_RADIUS" if rng.random() < 0.83 else "R_FREE",
                    "END_OP",
                )
            elif kind == "POCKET":
                cmd = (
                    kind,
                    "RECT",
                    "CENTER" if rng.random() < 0.8 else "FREE_XY",
                    "LW_FREE",
                    "DEPTH_HALF_PLATE" if rng.random() < 0.8 else "DEPTH_FREE",
                    "END_OP",
                )
            else:
                cmd = (kind, "CIRCLE", "CENTER" if rng.random() < 0.55 else "FREE_XY", "R_FREE", "END_OP")
            feature, doc = instantiate(doc, ops, cmd)
            ops.append(feature)
        tokens, _ = language(doc, ops)
        rows.append({"tokens": tokens + ["STOP"], "split": "train"})
    return rows


def train(steps=1800, model_dir=MODELS):
    random.seed(892)
    torch.manual_seed(892)
    device = device_for_run()
    public = list(read_lines(SYMBOLS))
    local = local_programs()
    training = [r for r in public if r["split"] == "train"]
    validation = [r for r in public if r["split"] == "val"]
    vocab = ["PAD", "UNK"] + sorted({s for r in training + local for s in r["tokens"]})
    model = CommandGPT(vocab).to(device)
    model_dir.mkdir(exist_ok=True)
    write_json(model_dir / "vocabulary.json", vocab)

    def series(rows):
        return [
            (np.asarray(model.ids(r["tokens"]), dtype=np.int64), [m["start"] for m in r.get("marks", [])])
            for r in rows
        ]

    train_set, val_set, fixtures = series(training), series(validation), series(local)

    def batch(rng, public_rows, count, include_local):
        batch = np.zeros((count, CONTEXT + 1), dtype=np.int64)
        for i in range(count):
            source = fixtures if include_local and rng.random() < 0.21 else public_rows
            row, marks = rng.choice(source)
            start = 0
            if len(row) > CONTEXT + 1:
                if marks and rng.random() < 0.68:
                    end = min(len(row), rng.choice(marks) + 17)
                    start = max(0, end - CONTEXT - 1)
                else:
                    start = rng.randrange(len(row) - CONTEXT)
            excerpt = row[start : start + CONTEXT + 1]
            batch[i, : len(excerpt)] = excerpt
        z = torch.as_tensor(batch, device=device)
        return z[:, :-1], z[:, 1:]

    rng = random.Random(3198)
    fixed = [batch(random.Random(710 + i), val_set, 20, False) for i in range(4)]
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    best = math.inf
    for step in range(1, steps + 1):
        warm = min(1.0, step / 60)
        lr = 0.00012 + 0.00088 * (0.5 + 0.5 * math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = lr * warm
        x, y = batch(rng, train_set, 26 if device.type == "cuda" else 8, True)
        model.train()
        pred = model(x)
        loss = F.cross_entropy(pred.flatten(0, 1), y.flatten(), ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                val = np.mean(
                    [
                        F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=0).item()
                        for x, y in fixed
                    ]
                )
            if val < best:
                best, selected = float(val), step
                torch.save(model.state_dict(), model_dir / "commands.pt")
            print(f"GPT {step}/{steps} validation token loss {val:.3f}", flush=True)
    result = {
        "architecture": "pre-LN decoder-only causal LM; tied input/output embeddings",
        "parameters": sum(p.numel() for p in model.parameters()),
        "vocabulary": len(vocab),
        "layers": LAYERS,
        "heads": HEADS,
        "width": WIDTH,
        "context": CONTEXT,
        "public_train_designs": len(training),
        "public_val_designs": len(validation),
        "local_training_fixture_draws": len(fixtures),
        "local_mixture_probability": 0.21,
        "steps": steps,
        "selected_step": selected,
        "validation_minibatch_nll": best,
    }
    write_json(model_dir / "command_metrics.json", result)
    print(result, flush=True)


def load_lm(path=MODELS, device=None):
    device = device or device_for_run()
    model = CommandGPT(json.loads((path / "vocabulary.json").read_text(encoding="utf-8")))
    model.load_state_dict(torch.load(path / "commands.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1800)
    train(p.parse_args().steps)
