"""CPU timing and numerical parity of symbolic diameter expressions under engineering edits."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns

import numpy as np

from workflow_relations import batch_bores


ROOT = Path(__file__).resolve().parent
DRAWING = ROOT / "examples/kcs_shoulder_run/local_input.json"
CATALOGUE = ROOT / "naval_data/flamingo/tables/Pipe_SCH-STD.csv"
SEED = 194763


def scalar_bores(actions, bindings, quantities, *, cache=False):
    """Scalar Python arithmetic; same units, admission policy and NumPy output types."""
    if not bindings:
        raise ValueError("Missing symbol bank")
    variants = len(next(iter(bindings.values())))
    if not variants or any(len(v) != variants or not all(map(math.isfinite, v)) for v in bindings.values()):
        raise ValueError("Bindings must share a finite vector of edit scenarios")
    valid = np.zeros(len(actions), dtype=bool)
    output = np.full((len(actions), variants), np.nan)
    memo = {}
    for i, op in enumerate(actions):
        if len(op) != 4 or op[:2] != ["OP.derive_bore", "REL.sum"]:
            continue
        a, b = op[2:]
        if any(ref not in bindings or quantities.get(ref) != "length" for ref in (a, b)):
            continue
        pair = tuple(sorted((a, b)))
        if cache and pair in memo:
            values = memo[pair]
        else:
            result = [x + y for x, y in zip(bindings[a], bindings[b])]
            values = result if all(math.isfinite(v) and v > 0 for v in result) else None
            if cache:
                memo[pair] = values
        if values is not None:
            valid[i] = True
            output[i] = values
    return valid, output


def edit_bank(variant_count, route_count):
    drawing = json.loads(DRAWING.read_bytes())["bindings"]
    with CATALOGUE.open(encoding="utf-8-sig", newline="") as f:
        sizes = [float(r["OD"])/1000 for r in csv.DictReader(f, delimiter=";") if r["PSize"].startswith("DN")]
    chosen = [drawing["ballast_od"], drawing["water_od"], *sizes[:route_count - 2]]
    routes = [f"pipe{i}_od" for i in range(route_count)]
    gaps = ["through_allowance"] if route_count == 2 else ["through_allowance", "sleeve_allowance", "deck_allowance"]
    nominal = dict(zip(routes, chosen))
    nominal.update(dict(zip(gaps, [drawing["diametral_clearance"], 0.016, 0.020])))
    nominal["pipe_axis_angle"] = 0.5
    bindings = {k: [] for k in nominal}
    # Each column is a separate CAD edit, including isolated swaps of the two primary spools.
    for i in range(variant_count):
        values = nominal.copy()
        if i in (1, 2):
            key = routes[i-1]
            values[key] = next(od for od in sizes if od > nominal[key])
        elif i >= 3:
            # Sweep a drawing allowance around nominal, with/without additional catalogue substitutions.
            values[gaps[i % len(gaps)]] *= 0.8 + 0.4 * (i - 2.5) / (variant_count - 2)
            if i % 3:
                key = routes[i % len(routes)]
                values[key] = next(od for od in sizes if od > nominal[key])
        for k in bindings:
            bindings[k].append(values[k])
    if len(set(zip(*bindings.values()))) != variant_count:
        raise AssertionError("An edit vector is duplicated")
    quantities = {k: "angle" if k == "pipe_axis_angle" else "length" for k in bindings}
    return bindings, quantities, routes, gaps


def candidates(n, routes, gaps):
    rng = random.Random(SEED)
    actions = []
    for i in range(n):
        # Independent proposals for this stage can repeat an expression or reverse its two arguments.
        operands = [routes[0], gaps[0]] if i % 3 == 0 else [rng.choice(routes), rng.choice(gaps)]
        if i % 2:
            operands.reverse()
        action = ["OP.derive_bore", "REL.sum", *operands]
        if i % 13 == 7:
            action[2] = "pipe_axis_angle"
        elif i % 13 == 11:
            action[3] = "unbound_od"
        elif i % 13 == 12:
            action[0] = "OP.FINISH"
        actions.append(action)
    return actions


def timers(functions, rounds):
    repeats = {}
    for name, fn in functions.items():
        for _ in range(3):
            fn()
        start = perf_counter_ns()
        for _ in range(5):
            fn()
        ns = (perf_counter_ns() - start) / 5
        repeats[name] = min(3000, max(1, round(12_000_000 / max(ns, 1))))
    measurements = {name: [] for name in functions}
    order = list(functions)
    rng = random.Random(SEED)
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            start = perf_counter_ns()
            for __ in range(repeats[name]):
                functions[name]()
            measurements[name].append((perf_counter_ns()-start) / repeats[name] / 1000)
    return {name: {"median_us": statistics.median(samples), "p25_us": float(np.percentile(samples, 25)),
                   "p75_us": float(np.percentile(samples, 75)), "calls_per_round": repeats[name]}
            for name, samples in measurements.items()}


def run(rounds=9):
    results = []
    for routes_n, n, variants in (
        (2, 1, 1), (2, 1, 3), (2, 8, 3), (2, 32, 3), (2, 32, 32),
        (12, 32, 32), (12, 128, 64), (12, 256, 128), (12, 512, 256),
    ):
        bindings, quantities, routes, gaps = edit_bank(variants, routes_n)
        actions = candidates(n, routes, gaps)
        funcs = {"batch_bores": lambda: batch_bores(actions, bindings, quantities),
                 "scalar": lambda: scalar_bores(actions, bindings, quantities),
                 "scalar_cached": lambda: scalar_bores(actions, bindings, quantities, cache=True)}
        valid, values = funcs["batch_bores"]()
        for name in ("scalar", "scalar_cached"):
            mask, reference = funcs[name]()
            np.testing.assert_array_equal(valid, mask)
            np.testing.assert_array_equal(np.isnan(values), np.isnan(reference))
            np.testing.assert_array_equal(values[valid], reference[valid])
        counts = Counter(tuple(sorted(op[2:])) for op, ok in zip(actions, valid) if ok)
        time = timers(funcs, rounds)
        results.append(dict(routes=routes_n, candidates=n, edits=variants, cells=n*variants,
                            accepted_candidates=int(sum(valid)), distinct_accepted_expressions=len(counts),
                            exact_parity_including_nan=True, timings=time,
                            speedup_vs_scalar=time["scalar"]["median_us"] / time["batch_bores"]["median_us"],
                            speedup_vs_cached_scalar=time["scalar_cached"]["median_us"] / time["batch_bores"]["median_us"]))
    return {
        "scope": "Numerical bore diameter = OD + diametral allowance. Validity is syntax, dimension and positive finite sum. Timing includes validating Python list inputs, duplicate handling and full NumPy output allocation. No training, model inference, OCCT or geometric verification timed.",
        "inputs": "KCS ballast and service-water nominal OD/diametral gap, public Flamingo Schedule-STD ODs; wider pools are synthetic design-study candidates. All edit columns within each scenario are distinct. Held units m except rejected angle. Timing uses mixed valid, wrong-dimension, unknown-symbol and wrong-operator proposals.",
        "hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (DRAWING, CATALOGUE, ROOT/"workflow_relations.py", Path(__file__))},
        "environment": dict(platform=platform.platform(), processor=os.getenv("PROCESSOR_IDENTIFIER") or platform.processor(),
                            python=sys.version.split()[0], numpy=np.__version__, cores=os.cpu_count()),
        "warmups_per_workload": 3, "timed_rounds": rounds, "round_order_seed": SEED,
        "total_cells_checked": sum(r["cells"] for r in results), "cases": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"out/workflow-decoder/relation-performance.json")
    p.add_argument("--rounds", type=int, default=9)
    args = p.parse_args()
    if args.rounds < 3:
        p.error("Use at least three measurement rounds")
    data = run(args.rounds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    for r in data["cases"]:
        print(r["candidates"], r["edits"], f'{r["timings"]["batch_bores"]["median_us"]:.2f} us',
              f'{r["speedup_vs_scalar"]:.2f}x scalar, {r["speedup_vs_cached_scalar"]:.2f}x cached')
