"""Predict a discrete expression and references to an editable document's symbol table."""

import math
import re

import torch
from torch import nn

from design_context import model_context


OPS = ("free", "equal", "half", "double", "sum", "double_plus")
TASK_BUDGET = 56


def words(text):
    text = re.sub(r"\$[A-Za-z_]\w*", "<symbol>", model_context(text)).casefold()
    text = re.sub(r"<q\d+>", "<quantity>", text)
    return [
        "text." + w
        for w in re.findall(r"<quantity>|<symbol>|[a-z]+|[\u3400-\u9fff]", text)
    ]


def prefix_tokens(doc):
    from cad_sequence import symbolic_view
    from sequence_model import encode

    return ["cad." + token for token in encode(symbolic_view(doc))[-40:]]


def inputs(
    prefix, brief, measure, sources, kernel=(), *, use_kernel=True, use_task=True
):
    seq = ["begin", *prefix]
    if use_kernel:
        seq += ["state." + k for k in kernel[:24]]
    if use_task:
        seq += words(brief)[:TASK_BUDGET]
    seq += ["target." + measure, "query"]
    bank = []
    for s in sources:
        features = ["qty.length", "argument." + s["measure"], *words(s["role"])]
        if s.get("op"):
            features.append("op." + s["op"])
        if use_kernel and s.get("observed"):
            features.append("observed." + s["observed"])
        bank.append(features)
    return seq, bank


def expressions(sources, measure):
    choices = [(0, -1, -1)]
    travel = {}
    for i, s in enumerate(sources):
        if s["measure"] == "travel":
            travel[s["role"]] = None if s["role"] in travel else i
    for i, s in enumerate(sources):
        if s["measure"] == "travel":
            continue
        if measure != "slot_length":
            choices.extend((op, i, -1) for op in (1, 2, 3))
        elif travel.get(s["role"]) is not None:
            choices.extend((op, i, travel[s["role"]]) for op in (4, 5))
    return choices


def collate(rows, lookup, device):
    def ids(tokens):
        return [lookup.get(t, 1) for t in tokens]

    size = len(rows)
    length = max(len(r[0]) for r in rows)
    count = max(1, max(len(r[1]) for r in rows))
    width = max(1, max((len(f) for r in rows for f in r[1]), default=0))
    options = max(len(r[2]) for r in rows)
    seq = torch.zeros(size, length, dtype=torch.long)
    bank = torch.zeros(size, count, width, dtype=torch.long)
    choices = torch.zeros(size, options, 3, dtype=torch.long)
    valid = torch.zeros(size, options, dtype=torch.bool)
    for i, (tokens, symbols, items) in enumerate(rows):
        seq[i, : len(tokens)] = torch.tensor(ids(tokens))
        for j, features in enumerate(symbols):
            bank[i, j, : len(features)] = torch.tensor(ids(features))
        choices[i, : len(items)] = torch.tensor(
            [(op, a + 1, b + 1) for op, a, b in items]
        )
        valid[i, : len(items)] = True
    return tuple(t.to(device) for t in (seq, bank, choices, valid))


class RelationPointer(nn.Module):
    def __init__(self, vocab, width=40):
        super().__init__()
        self.vocab = list(vocab)
        self.lookup = {t: i for i, t in enumerate(vocab)}
        self.tokens = nn.Embedding(len(vocab), width, padding_idx=0)
        self.position = nn.Embedding(128, width)
        self.decoder = nn.TransformerEncoderLayer(
            width, 4, width * 2, dropout=0, batch_first=True, norm_first=True
        )
        self.key = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )
        self.query = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.op = nn.Linear(width, len(OPS))
        self.pointer = nn.ModuleList(
            [nn.Linear(width, len(OPS) * width) for _ in range(2)]
        )

    def forward(self, seq, bank, choices, valid, *, source_mask=None):
        device = seq.device
        # Keep the operation and request token at the end even for a long operator brief.
        length = min(seq.size(1), self.position.num_embeddings)
        sizes = seq.ne(0).sum(1)
        pos = torch.arange(length, device=device)
        seq = seq.gather(
            1,
            (pos[None, :] + (sizes - length).clamp_min(0)[:, None]).clamp_max(
                seq.size(1) - 1
            ),
        )
        x = self.tokens(seq) + self.position(pos)
        causal = torch.ones(length, length, dtype=torch.bool, device=device).triu(1)
        hidden = self.decoder(x, src_mask=causal)
        q = hidden[torch.arange(len(seq), device=device), sizes.clamp_max(length) - 1]
        present = bank.ne(0)
        keys = self.key(
            self.tokens(bank).sum(2) / present.sum(2).clamp_min(1).unsqueeze(-1)
        )
        scale = math.sqrt(q.size(-1))
        logits = torch.einsum("bd,bnd->bn", self.query(q), keys) / scale
        visible = present.any(2)
        if source_mask is not None:
            if source_mask.shape != visible.shape or source_mask.dtype != torch.bool:
                raise ValueError("The phase attention mask must match the symbol bank.")
            visible = visible & source_mask
        weights = logits.masked_fill(~visible, -1e4).softmax(-1) * visible
        q = self.norm(q + torch.einsum("bn,bnd->bd", weights, keys))
        rows = torch.arange(len(seq), device=device)[:, None]
        op, first, second = choices.unbind(-1)
        score = self.op(q)[rows, op]
        for project, index in zip(self.pointer, (first, second)):
            queries = project(q).reshape(len(seq), len(OPS), -1)
            pointers = torch.einsum("bod,bnd->bon", queries, keys) / scale
            pointers = nn.functional.pad(pointers, (1, 0))
            score = score + pointers[rows, op, index]
        return score.masked_fill(~valid, -torch.inf)
