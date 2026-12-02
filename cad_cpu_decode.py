"""Single-action CPU decoding with prefix-dependent compiler constraints."""

import math

import torch
from torch.nn import functional as F

from workflow_runtime import END, PAD, START, UNKNOWN


def restricted_scores(model, hidden, bank, ids):
    """Score allowed IDs and preserve the learned mixture over *all* copy symbols."""
    h = hidden[:, 0]
    pointer = model.pointer
    if bank is None or pointer is None:
        return F.linear(h, model.word.weight.index_select(0, ids))
    slots = pointer.slots.index_select(0, ids)
    symbol = slots >= 0
    if not symbol.any():
        return F.linear(h, model.word.weight.index_select(0, ids))
    base = F.linear(h, model.word.weight.index_select(0, pointer.symbol_ids))
    batch = torch.arange(len(h), device=h.device)
    symbols = pointer.symbol_logits(base.float(), h, bank, batch)
    if symbol.all():
        return symbols.index_select(1, slots)
    result = F.linear(h, model.word.weight.index_select(0, ids))
    result[:, symbol] = symbols.index_select(1, slots[symbol]).to(result.dtype)
    return result


@torch.inference_mode()
def decode(
    engine,
    context,
    compiler=None,
    *,
    feedback=(),
    temperature=0.0,
    seed=0,
    sparse=False,
):
    """Predict one action, preserving EOS and reporting failures without committing edits.

    Feedback is a list of model-facing tokens. Only known tokens fitting after the
    committed context are appended. The compiler is built separately from kernel facts.
    """
    if engine.device.type != "cpu" or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Expected a CPU model and a finite nonnegative temperature")
    if isinstance(feedback, (str, bytes)):
        raise TypeError("Pass feedback as a sequence of symbolic tokens")
    prompt = engine.prompt(context)
    controls = {PAD, START, END, UNKNOWN, "TASK", "KERNEL", "HISTORY"}
    visible, oov = [], []
    for token in feedback:
        if not isinstance(token, str) or token in controls:
            raise ValueError(
                "Feedback must contain symbolic tokens without section boundaries"
            )
        (visible if token in engine.lookup else oov).append(token)
    room = engine.context - engine.output_limit - (len(prompt) - 1)
    used = visible[:room]
    prompt = [*prompt[:-1], *(engine.lookup[t] for t in used), prompt[-1]]
    forbidden = [engine.lookup[t] for t in (PAD, START, UNKNOWN)]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tokens = []
    trace = []
    reason = "budget"
    cache = last = None
    for step in range(engine.output_limit):
        allowed = compiler.allowed(tokens) if compiler is not None else None
        ids = None
        if allowed is not None:
            support = sorted(
                engine.lookup[t]
                for t in allowed
                if t in engine.lookup and engine.lookup[t] not in forbidden
            )
            trace.append(
                {"slot": step, "allowed": sorted(allowed), "bound_count": len(support)}
            )
            if not support:
                reason = "no_valid_binding"
                break
            ids = torch.tensor(support, dtype=torch.long)
        if step == 0:
            logits, cache = engine.model.prefill(
                torch.tensor([prompt], dtype=torch.long)
            )
        elif sparse and ids is not None:
            hidden, bank, cache = engine.model.advance(last, cache)
            logits = (
                restricted_scores(engine.model, hidden, bank, ids)
                if len(ids) > 1
                else None
            )
        else:
            logits, cache = engine.model.decode_step(last, cache)
        if ids is None:
            logits[:, forbidden] = -torch.inf
        elif logits is not None and (not sparse or step == 0):
            logits = logits.index_select(1, ids)
        if ids is not None and len(ids) == 1:
            choice = ids
        else:
            scores = logits.float().flatten()
            if (
                not torch.isfinite(scores).any()
                or torch.isnan(scores).any()
                or torch.isposinf(scores).any()
            ):
                reason = "nonfinite_scores"
                break
            if temperature:
                probabilities = ((scores - scores.max()) / temperature).softmax(0)
                local = torch.multinomial(probabilities, 1, generator=generator)
            else:
                local = scores.argmax().view(1)
            choice = ids.index_select(0, local) if ids is not None else local
        token = engine.words[int(choice.item())]
        if token == END:
            reason = "end"
            break
        tokens.append(token)
        last = choice.reshape(1, 1)
    return {
        "tokens": tokens,
        "ended": reason == "end",
        "stop_reason": reason,
        "masked_steps": len(trace),
        "singleton_steps": sum(t["bound_count"] == 1 for t in trace),
        "mask_trace": trace,
        "feedback_tokens_used": used,
        "feedback_oov": oov,
        "feedback_overflow": visible[len(used) :],
    }
