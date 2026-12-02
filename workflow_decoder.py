"""Causal transformer for tokenized CAD operations, references and constraints."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def rotary(x, cosine, sine):
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack(
        (even * cosine - odd * sine, odd * cosine + even * sine), dim=-1
    ).flatten(-2)


class WorkflowBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.feed_norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 4 * width, bias=False)
        self.contract = nn.Linear(4 * width, width, bias=False)

    def forward(self, hidden, cosine, sine, past=None, cache=False):
        batch, length, width = hidden.shape
        packed = self.qkv(self.attention_norm(hidden)).view(
            batch, length, 3, self.heads, width // self.heads
        )
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
        cosine = cosine.to(query.dtype)
        sine = sine.to(query.dtype)
        query, key = rotary(query, cosine, sine), rotary(key, cosine, sine)
        if past is not None:
            key = torch.cat((past[0], key), dim=2)
            value = torch.cat((past[1], value), dim=2)
        attended = F.scaled_dot_product_attention(
            query, key, value, is_causal=past is None
        )
        hidden = hidden + self.project(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        updated = hidden + self.contract(
            F.gelu(self.expand(self.feed_norm(hidden)), approximate="tanh")
        )
        return (updated, (key, value)) if cache else updated


class SourcePointer(nn.Module):
    """Redistribute symbol probability onto editable references observed before generation."""

    def __init__(self, width, vocab_size, symbol_ids):
        super().__init__()
        self.key = nn.Linear(width, 64, bias=False)
        self.query = nn.Linear(width, 64, bias=False)
        self.gate = nn.Linear(width, 1)
        self.register_buffer("symbol_ids", torch.tensor(symbol_ids), persistent=False)
        slots = torch.full((vocab_size,), -1, dtype=torch.long)
        slots[self.symbol_ids] = torch.arange(len(symbol_ids))
        self.register_buffer("slots", slots, persistent=False)

    def bank(self, hidden, ids, before):
        local = self.slots[ids]
        is_source = before & (local >= 0)
        locations = is_source.nonzero(as_tuple=False)
        size = int(is_source.sum(1).max().item())
        if not size:
            return None
        batch, token = locations.unbind(1)
        offset = is_source.long().cumsum(1)[batch, token] - 1
        where = ids.new_zeros((len(ids), size))
        where[batch, offset] = token
        valid = (
            torch.arange(size, device=ids.device)[None, :] < is_source.sum(1)[:, None]
        )
        keys = self.key(
            hidden[torch.arange(len(ids), device=ids.device)[:, None], where]
        )
        return keys, local.gather(1, where).clamp_min(0), valid

    def adjust(self, logits, hidden, bank, coordinates):
        if bank is None or not len(coordinates):
            return logits
        batch, token = coordinates.unbind(1)
        base = logits[batch[:, None], token[:, None], self.symbol_ids].float()
        combined = self.symbol_logits(base, hidden[batch, token], bank, batch)
        result = logits.clone()
        result[batch[:, None], token[:, None], self.symbol_ids] = combined.to(
            result.dtype
        )
        return result

    def symbol_logits(self, base, h, bank, batch):
        """Mix source attention with logits over the complete source-symbol alphabet."""
        keys, slots, valid = bank
        query = self.query(h)
        scores = (keys[batch] * query[:, None]).sum(-1).float() / (
            query.size(-1) ** 0.5
        )
        scores = scores.masked_fill(~valid[batch], -1e8)
        weights = scores.softmax(-1) * valid[batch]
        copy = weights.new_zeros((len(batch), len(self.symbol_ids)))
        copy.scatter_add_(1, slots[batch], weights)
        mix = self.gate(h).float().sigmoid() * valid[batch].any(1, keepdim=True)
        distribution = (1 - mix) * base.softmax(-1) + mix * copy
        return (
            base.logsumexp(-1, keepdim=True) + distribution.clamp_min(1e-30).log()
        )


class WorkflowDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        width: int,
        layers: int,
        heads: int,
        context: int,
        symbol_ids=None,
    ):
        super().__init__()
        if min(vocab_size, width, layers, heads, context) < 1 or width % (2 * heads):
            raise ValueError(
                "Positive dimensions and an even integral head width are required."
            )
        self.context = context
        self.gradient_checkpointing = False
        self.word = nn.Embedding(vocab_size, width)
        self.pointer = (
            SourcePointer(width, vocab_size, symbol_ids) if symbol_ids else None
        )
        self.blocks = nn.ModuleList(WorkflowBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        head_width = width // heads
        frequencies = 10000 ** (
            -torch.arange(0, head_width, 2, dtype=torch.float32) / head_width
        )
        angles = torch.outer(torch.arange(context, dtype=torch.float32), frequencies)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for projection in (block.project, block.contract):
                nn.init.normal_(projection.weight, std=0.02 / (2 * layers) ** 0.5)

    def _hidden(self, input_ids, past=None, cache=False):
        start = 0 if past is None else past[0][0].size(2)
        end = start + input_ids.size(1)
        if input_ids.ndim != 2 or end <= start or end > self.context:
            raise ValueError(
                "Expected a nonempty sequence within the configured context."
            )
        cosine, sine = self.cosine[start:end], self.sine[start:end]
        hidden = self.word(input_ids)
        updated = []
        for i, block in enumerate(self.blocks):
            if cache:
                hidden, kv = block(
                    hidden, cosine, sine, past[i] if past is not None else None, True
                )
                updated.append(kv)
            elif self.training and self.gradient_checkpointing:
                hidden = checkpoint(block, hidden, cosine, sine, use_reentrant=False)
            else:
                hidden = block(hidden, cosine, sine)
        return self.norm(hidden), updated

    def forward(self, input_ids):
        hidden, _ = self._hidden(input_ids)
        return self.logits_from_hidden(input_ids, hidden)

    def logits_from_hidden(self, input_ids, hidden):
        """Apply the standard tied output head and optional pointer to decoder states."""
        logits = F.linear(hidden, self.word.weight)
        if self.pointer is not None:
            decoding = (input_ids == 2).long().cumsum(1) > 0
            bank = self.pointer.bank(hidden, input_ids, ~decoding)
            return self.pointer.adjust(
                logits,
                hidden,
                bank,
                (decoding & input_ids.ne(0)).nonzero(as_tuple=False),
            )
        return logits

    @torch.inference_mode()
    def prefill(self, input_ids):
        """Equal-length unpadded prompts. Returns next-token logits [B,V] and layer KV pairs."""
        hidden, cache = self._hidden(input_ids, cache=True)
        logits = F.linear(hidden[:, -1:], self.word.weight)
        if self.pointer is not None:
            before = (input_ids == 2).long().cumsum(1) == 0
            bank = self.pointer.bank(hidden, input_ids, before)
            indices = torch.zeros(
                len(input_ids), device=input_ids.device, dtype=torch.long
            )
            positions = torch.stack(
                (torch.arange(len(input_ids), device=input_ids.device), indices), 1
            )
            logits = self.pointer.adjust(logits, hidden[:, -1:], bank, positions)
            cache = (cache, bank)
        return logits[:, 0], cache

    @torch.inference_mode()
    def advance(self, input_ids, past):
        """Append one token, keeping its hidden state available for a restricted output head."""
        bank = None
        if self.pointer is not None:
            past, bank = past
        if (
            input_ids.ndim != 2
            or input_ids.size(1) != 1
            or len(past) != len(self.blocks)
        ):
            raise ValueError(
                "Expected one new token and a populated cache for every layer."
            )
        hidden, cache = self._hidden(input_ids, past, cache=True)
        return hidden, bank, (cache, bank) if self.pointer is not None else cache

    @torch.inference_mode()
    def decode_step(self, input_ids, past):
        """Append one token [B,1] per prompt and return next-token logits and new cache."""
        hidden, bank, cache = self.advance(input_ids, past)
        logits = F.linear(hidden, self.word.weight)
        if self.pointer is not None:
            positions = torch.stack(
                (
                    torch.arange(len(input_ids), device=input_ids.device),
                    torch.zeros_like(input_ids[:, 0]),
                ),
                1,
            )
            logits = self.pointer.adjust(logits, hidden, bank, positions)
        return logits[:, 0], cache
