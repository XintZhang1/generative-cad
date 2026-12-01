"""Rank executable continuations using decoder scores and validation-selected geometry cost."""

import json
import math
from command_lm import MODELS
from kernel import volume
from refine import public_prefix


def settings(path=MODELS):
    f = path / "public_ranking.json"
    return json.loads(f.read_text(encoding="utf-8"))["selected"] if f.exists() else {"mix": 0.0, "cost": 0.0}


def mixture(first, second, mix):
    p = dict(first)
    q = dict(second)
    return sorted(((c, (1 - mix) * p[c] + mix * q[c]) for c in p), key=lambda x: -x[1])


def ranks(base, refined, prefix, sketch, options, mix):
    if mix == 0:
        return base.rank(prefix, options)
    ctx = public_prefix(refined, prefix, sketch)
    if mix == 1:
        return refined.rank(ctx, options)
    return mixture(base.rank(prefix, options), refined.rank(ctx, options), mix)


def choose(ranked, obtain, original_volume, cost=0.0, budget=8):
    best = None
    for rank, (cmd, score) in enumerate(ranked[:budget], 1):
        raw = math.log(max(score, 1e-30))
        if best is not None and raw <= best[0]:
            break
        shape = obtain(cmd)
        if shape is None:
            continue
        # A measured candidate volume is available only after the user's symbol is bound.
        price = abs(math.log(volume(shape) / original_volume))
        adjusted = raw - cost * price
        if best is None or adjusted > best[0]:
            best = (adjusted, cmd, score, shape, rank)
    return None if best is None else best[1:]
