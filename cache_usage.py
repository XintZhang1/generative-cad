"""Token-weighted DeepSeek measurements from physical requests, including discarded work."""

from math import ceil


def summarize(calls):
    hits = misses = completions = measured = 0
    elapsed = []
    for call in calls:
        receipt = call["receipt"] or {}
        keys = ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens", "prompt_tokens")
        if all(type(receipt.get(k)) is int and receipt[k] >= 0 for k in keys):
            hit, miss, output, prompt = (receipt[k] for k in keys)
            if hit + miss == prompt:
                measured += 1
                hits += hit
                misses += miss
                completions += output
        if type(receipt.get("elapsed_s")) in (float, int):
            elapsed.append(receipt["elapsed_s"])
    elapsed.sort()
    return {
        "calls": len(calls),
        "metered_calls": measured,
        "pending_receipts": sum(c["receipt"] is None for c in calls),
        "errors": sum(bool(c.get("error")) for c in calls),
        "discarded_at_return": sum(bool(c.get("discarded")) for c in calls),
        "delivered_to_caller": sum(c.get("consumed") == 1 for c in calls),
        "delivery_unrecorded": sum(c.get("consumed") is None for c in calls),
        "hit_tokens": hits, "miss_tokens": misses, "output_tokens": completions,
        "input_hit_fraction": hits / (hits + misses) if hits + misses else None,
        "elapsed_samples": len(elapsed),
        "p50_s": elapsed[ceil(len(elapsed)*0.50)-1] if elapsed else None,
        "p95_s": elapsed[ceil(len(elapsed)*0.95)-1] if elapsed else None,
    }


def usage_report(calls):
    return {
        "total": summarize(calls),
        "by_purpose": {
            purpose: summarize([c for c in calls if c["purpose"] == purpose])
            for purpose in sorted({c["purpose"] for c in calls})
        },
    }
