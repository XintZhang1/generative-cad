"""Train a causal CAD policy on authored AI preferences with supervised warm-up and DPO."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from environment_trace import encode
from local_trace_decoder import projection
from scene_generation import dump
from workflow_decoder import WorkflowDecoder
from workflow_runtime import END, START, UNKNOWN, precision, vocabulary


ROOT = Path(__file__).resolve().parent
RUBRIC = ROOT / "quality" / "trace_preferences.json"


def examples(count, seed, validation=False, compiler_feedback=False):
    rng = random.Random(seed)
    policy = json.loads(RUBRIC.read_bytes())
    rows = []
    for family in range(count):
        role = rng.choice(["ballast", "service_water"])
        other = "service_water" if role == "ballast" else "ballast"
        priority = rng.choice(policy["validation" if validation else "train"][role])
        later = rng.choice(policy["deferred"][other])
        phrases = [priority, later]
        rng.shuffle(phrases)
        task = " ".join(
            [
                *[
                    "Two services share the frame.",
                    "Release one line in the current shift.",
                ][: rng.randrange(3)],
                *phrases,
            ]
        )
        # Training and validation use disjoint raw identifiers; the actual fixtures supply their own.
        offset = 100 if validation else 20
        rr, od, ss, dd, host, allow = [
            "S" + str(n) for n in rng.sample(range(offset, offset + 50), 6)
        ]
        routes = {
            role: {"ref": rr, "outer_diameter": od},
            other: {"ref": ss, "outer_diameter": dd},
        }
        state = {
            "task": task,
            "routes": routes,
            "host": host,
            "allowance": allow,
            "kernel": {"material_at_route": {rr: True, ss: True}},
            "history": [],
        }
        steps = [
            ["OP.locate_crossing", rr, host],
            ["OP.derive_bore", "REL.sum", od, allow],
            ["OP.cut_passage", host, rr],
        ]
        for stage in range(4):
            context, refs, parts = projection(state, [])
            a = {v: k for k, v in refs.items()}
            selected, other_ref = a[rr], a[ss]
            target = [
                ["OP.locate_crossing", selected, "H", "P" + str(parts.index(priority))],
                ["OP.derive_bore", "REL.sum", a[od], "A"],
                ["OP.cut_passage", "H", selected],
                ["FINISH"],
            ][stage]
            rejected = [
                ["OP.locate_crossing", other_ref, "H", "P" + str(parts.index(later))],
                ["OP.derive_bore", "REL.sum", a[dd], "A"],
                ["OP.cut_passage", "H", other_ref],
                ["OP.cut_passage", "H", selected],
            ][stage]
            rows.append(
                {
                    "context": context,
                    "target": target,
                    "rejected": rejected,
                    "family": family,
                    "frame": "clean",
                }
            )
            code = [
                "WRONG_REFERENCE_TYPE",
                "WRONG_REFERENCE_TYPE",
                "KERNEL_ACTION_PRECONDITION",
                "KERNEL_UNFINISHED_PASSAGE",
            ][stage]
            bad = [refs.get(t, t) for t in rejected if not t.startswith("P")]
            feedback = {
                "event": "check_failed",
                "check": {"code": code},
                "attempted": {"tokens": bad},
            }
            if compiler_feedback and stage < 3:
                from cad_ref_compiler import ReferenceCompiler
                from workflow_corpus import penetration_context

                packet = penetration_context(
                    routes=[
                        {
                            "role": k,
                            "ref": v["ref"],
                            "od": v["outer_diameter"],
                            "crosses": [host],
                        }
                        for k, v in routes.items()
                    ],
                    hosts=[{"role": "frame", "ref": host}],
                    requested_route="",
                    requested_host="frame",
                    history=state["history"],
                    allowance=allow,
                )
                bad = [
                    ["OP.locate_crossing", host, rr],
                    ["OP.derive_bore", "REL.sum", rr, allow],
                    ["OP.cut_passage", rr, host],
                ][stage]
                check = ReferenceCompiler(packet).check({"tokens": bad, "ended": True})
                if check["status"] != "reject":
                    raise ValueError(
                        "The constructed negative must fail the actual compiler."
                    )
                feedback = {
                    "event": "check_failed",
                    "check": check,
                    "attempted": {"tokens": bad},
                }
                rejected = [a.get(t, t) for t in bad]
            if stage < 3:
                # The edited prefix and last attempted action remain distinct in a repair example.
                rows.append(
                    {
                        "context": projection(state, [feedback])[0],
                        "target": target,
                        "rejected": rejected,
                        "family": family,
                        "frame": "compiler_repair"
                        if compiler_feedback
                        else "synthetic_repair",
                        "check": feedback["check"],
                    }
                )
                state["history"].append(steps[stage])
                if stage == 2:
                    state["kernel"]["material_at_route"][rr] = False
        symbols = {
            "s" + str(n): {"state": "resolved"}
            for n in rng.sample(range(offset, offset + 50), rng.randint(3, 8))
        }
        dim, wrong = rng.sample(list(symbols), 2)
        hist = [
            {"id": "f" + str(i), "op": op}
            for i, op in enumerate(
                rng.choice(
                    [
                        ["Workplane", "cylinder", "faces", "workplane"],
                        ["Workplane", "rect", "extrude", "faces", "workplane"],
                        ["Workplane", "circle", "extrude", "faces", "workplane"],
                    ]
                )
            )
        ]
        cad = {
            "symbols": symbols,
            "active": hist[-1]["id"],
            "history": hist,
            "task": rng.choice(
                [
                    "Drill the specified through bore on the prepared face.",
                    "Machine the sleeve to its required bore diameter.",
                ]
            ),
            "through_bore": {"diameter": "$" + dim, "status": "unmet"},
            "cae": {"status": "within_limit"},
        }
        context, refs, _ = projection(cad, [])
        a = {v: k for k, v in refs.items()}
        good = ["HOLE", a[cad["active"]], a[dim]]
        bad = ["HOLE", a[cad["active"]], a[wrong]]
        rows.append(
            {
                "context": context,
                "target": good,
                "rejected": bad,
                "family": family,
                "frame": "clean",
            }
        )
        hist.append({"id": "cut", "op": "hole"})
        cad["active"] = "cut"
        for status, load, op in [
            ("verified", "within_limit", "FINISH"),
            ("unmet", "within_limit", "REVISE_HOLE"),
            ("verified", "over_limit", "ASK"),
        ]:
            cad["through_bore"]["status"] = status
            cad["cae"]["status"] = load
            trace = (
                [
                    {
                        "event": "check_failed",
                        "check": {"code": "invalid_decision"},
                        "attempted": {},
                    }
                ]
                if op == "REVISE_HOLE"
                else []
            )
            context, refs, _ = projection(cad, trace)
            a = {v: k for k, v in refs.items()}
            good = [op, a["cut"], a[dim]] if op == "REVISE_HOLE" else [op]
            rows.append(
                {
                    "context": context,
                    "target": good,
                    "rejected": ["FINISH"] if op != "FINISH" else bad,
                    "family": family,
                    "frame": "synthetic_repair" if trace else "clean",
                }
            )
    return rows


def pack(rows, lookup):
    out = []
    for row in rows:
        prompt = [lookup.get(t, lookup[UNKNOWN]) for t in row["context"]] + [
            lookup[START]
        ]

        def seq(key):
            label = [lookup.get(t, lookup[UNKNOWN]) for t in row[key]] + [lookup[END]]
            return (prompt + label[:-1], [-100] * (len(prompt) - 1) + label)

        out.append((seq("target"), seq("rejected")))
    return out


def batch(pairs, device):
    n = max(len(x) for x, y in pairs)
    x = torch.tensor([xs + [0] * (n - len(xs)) for xs, ys in pairs], device=device)
    y = torch.tensor([ys + [-100] * (n - len(ys)) for xs, ys in pairs], device=device)
    return x, y


def scores(model, xy):
    x, y = xy
    logits = model(x).float()
    logp = -F.cross_entropy(
        logits.transpose(1, 2), y, reduction="none", ignore_index=-100
    )
    return logp.sum(1), logp.sum() / y.ne(-100).sum()


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a local CUDA device.")
    device = torch.device("cuda")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "preferences.jsonl").exists():
        raise FileExistsError("Use a new experiment directory.")
    train_rows = examples(
        args.families, args.seed, compiler_feedback=args.compiler_feedback
    )
    val_rows = examples(64, args.seed + 1001, True, args.compiler_feedback)
    with (folder / "preferences.jsonl").open("x", encoding="utf8") as f:
        for row in train_rows:
            f.write(encode(row) + "\n")
    vocab = vocabulary(train_rows)
    lookup = {w: i for i, w in enumerate(vocab)}
    train_data, val = pack(train_rows, lookup), pack(val_rows, lookup)
    arch = {"width": 192, "layers": 4, "heads": 4, "context": 256}
    if max(len(x[0][0]) for x in train_data + val) > arch["context"]:
        raise ValueError("Dataset exceeds the model context.")
    model = WorkflowDecoder(len(vocab), **arch).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=6e-4)
    report = {
        "model": "local-cad-trace-decoder",
        "seed": args.seed,
        "device": torch.cuda.get_device_name(),
        "architecture": arch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_pairs": len(train_data),
        "compiler_pairs": sum(r["frame"] == "compiler_repair" for r in train_rows),
        "sft_anchor": args.sft_anchor,
        "validation_pairs": len(val),
        "families": args.families,
        "preferences_sha256": sha256(
            (folder / "preferences.jsonl").read_bytes()
        ).hexdigest(),
        "rubric_sha256": sha256(RUBRIC.read_bytes()).hexdigest(),
        "stages": [],
    }
    for name, steps in (("sft", args.sft_steps), ("dpo", args.dpo_steps)):
        ref = deepcopy(model).eval().requires_grad_(False) if name == "dpo" else None
        if ref:
            optim = torch.optim.AdamW(model.parameters(), lr=5e-5)
        start = perf_counter()
        for i in range(steps):
            model.train()
            pairs = rng.choices(train_data, k=32)
            chosen = batch([x[0] for x in pairs], device)
            with precision(device):
                if ref is None:
                    _, mean = scores(model, chosen)
                    loss = -mean
                else:
                    combined = batch(
                        [x[0] for x in pairs] + [x[1] for x in pairs], device
                    )
                    lp, _ = scores(model, combined)
                    with torch.no_grad():
                        base, _ = scores(ref, combined)
                    pos, neg = (lp - base).chunk(2)
                    loss = -F.logsigmoid(0.15 * (pos - neg)).mean()
                    if args.sft_anchor:
                        # Keep calibrated END and syntax probabilities while improving pairwise preference.
                        n = len(pairs)
                        loss -= (
                            args.sft_anchor
                            * lp[:n].sum()
                            / combined[1][:n].ne(-100).sum()
                        )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        model.eval()
        right, total = 0, 0
        with torch.inference_mode(), precision(device):
            for j in range(0, len(val), 32):
                pairs = val[j : j + 32]
                lp, _ = scores(
                    model, batch([p[0] for p in pairs] + [p[1] for p in pairs], device)
                )
                a, b = lp.chunk(2)
                right += int((a > b).sum())
                total += len(a)
        path = folder / (name + ".pt")
        torch.save(
            {
                "format": "cad-trace-decoder/1",
                "architecture": arch,
                "vocab": vocab,
                "weights": model.cpu().state_dict(),
            },
            path,
        )
        model.to(device)
        report["stages"].append(
            {
                "stage": name,
                "steps": steps,
                "seconds": round(elapsed, 2),
                "heldout_preferred": right,
                "heldout_pairs": total,
                "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
        print(name, steps, right, total, round(elapsed, 2), flush=True)
        dump(folder / "training.json", report)
    report["peak_gpu_allocated_mib"] = round(
        torch.cuda.max_memory_allocated() / 2**20, 1
    )
    dump(folder / "training.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--compiler-feedback", action="store_true")
    p.add_argument("--sft-anchor", type=float, default=0.0)
    p.add_argument("--families", type=int, default=640)
    p.add_argument("--sft-steps", type=int, default=700)
    p.add_argument("--dpo-steps", type=int, default=160)
    train(p.parse_args())
