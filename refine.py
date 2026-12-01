"""Fine-tune the causal decoder on next commands with a compact, prefix-only region graph."""

import json
import math
import random
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from command_lm import CONTEXT, MODELS, CommandGPT, device_for_run, load_lm
from fusion import FUSION, PREFIX, SYMBOLS
from prepare import read_lines, write_json


def region_context(prefix, sk):
    # Geometric observations are ordinal/incidence facts. They never create a driving constraint.
    sketch_curves = sk.get("curves", {})
    profiles = list(sk["profiles"].values())
    data, edges, areas = [], [], []
    for i, p in enumerate(profiles):
        outer, inner = set(), []
        data.extend(
            [f"R{i}", "HAS_INNER" if any(not loop["is_outer"] for loop in p["loops"]) else "NO_INNER"]
        )
        for loop in p["loops"]:
            curves = loop["profile_curves"]
            handles = frozenset(c.get("curve") for c in curves)
            if loop["is_outer"]:
                outer.update(handles)
                types = {c["type"] for c in curves}
                data.append(
                    "DISK_LOOP"
                    if types == {"Circle3D"}
                    else "POLYGON_LOOP"
                    if types == {"Line3D"}
                    else "CURVED_LOOP"
                )
                if all(c.get("curve") in sketch_curves for c in curves) and curves:
                    flags = [sketch_curves[c["curve"]].get("reference", False) for c in curves]
                    data.append(
                        "PROJECTED_BOUNDARY"
                        if all(flags)
                        else "MIXED_BOUNDARY"
                        if any(flags)
                        else "DRAWN_BOUNDARY"
                    )
            else:
                inner.append(handles)
        edges.append((outer, inner))
        areas.append(p.get("properties", {}).get("area"))
    for i, (outer, inner) in enumerate(edges):
        for j, (other, _) in enumerate(edges):
            if i != j and other and other in inner:
                data.extend([f"R{i}", "SHARES_INNER_WITH", f"R{j}"])
    if all(isinstance(a, (int, float)) and math.isfinite(a) for a in areas) and len(areas) > 1:
        order = sorted(range(len(areas)), key=lambda i: areas[i])
        data.extend(["AREA_ORDER", f"R{order[0]}"])
        for a, b in zip(order, order[1:]):
            same = math.isclose(areas[a], areas[b], rel_tol=1e-7)
            data.extend(["EQUAL_AREA" if same else "SMALLER_THAN", f"R{b}"])
    past = [t for t in prefix if t in ("JOIN", "CUT", "INTERSECT", "NEW_BODY")][-4:]
    return [*prefix, "PAST_MODES", *past, "VISIBLE_REGIONS", *data, "END_REGIONS"]


def public_prefix(model, prefix, sketch):
    return region_context(prefix, sketch) if "VISIBLE_REGIONS" in model.lookup else prefix


def specialized(path=MODELS, device=None):
    device = device or device_for_run()
    checkpoint = path / "public_commands.pt"
    if not checkpoint.is_file():
        return load_lm(path, device)
    vocab = json.loads((path / "public_vocabulary.json").read_text(encoding="utf-8"))
    model = CommandGPT(vocab)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def training_tasks(rows):
    samples = {"train": [], "val": []}
    with zipfile.ZipFile(FUSION) as archive:
        for row in rows:
            if row["split"] not in samples:
                continue
            raw = json.loads(archive.read(PREFIX + row["id"] + ".json"))
            entities = raw["entities"]
            timeline = sorted(raw["timeline"], key=lambda t: t["index"])
            for i, m in enumerate(row["marks"]):
                command = m["command"]
                if i == 0 or command[1] != "USE_LAST" or row["tokens"][m["start"] - 1] != "END_SKETCH":
                    continue
                active = next(
                    (
                        t
                        for t in reversed(timeline)
                        if t["index"] < m["timeline"] and entities[t["entity"]]["type"] == "Sketch"
                    ),
                    None,
                )
                if active is None:
                    continue
                context = region_context(row["tokens"][: m["start"]], entities[active["entity"]])
                following = row["tokens"][m["start"] + len(command)]
                samples[row["split"]].append((context, command + [following]))
    return samples


def train(steps=800):
    device = device_for_run()
    torch.manual_seed(7193)
    data = training_tasks(read_lines(SYMBOLS))
    base = load_lm(device=device)
    extra = sorted({t for p, _ in data["train"] for t in p} - set(base.vocab))
    vocab = base.vocab + extra
    model = CommandGPT(vocab).to(device)
    weights = base.state_dict()
    with torch.no_grad():
        model.word.weight[: len(base.vocab)].copy_(weights.pop("word.weight"))
        model.load_state_dict(weights, strict=False)
    del base
    write_json(MODELS / "public_vocabulary.json", vocab)

    def arrays(rows):
        result = []
        for p, c in rows:
            ctx = model.ids(p[-(CONTEXT - len(c)) :])
            target = model.ids(c)
            result.append((ctx, target))
        return result

    train_rows, val_rows = arrays(data["train"]), arrays(data["val"])
    rng = random.Random(301)

    def get_batch(rows):
        length = max(len(p) + len(c) - 1 for p, c in rows)
        x, y = np.zeros((len(rows), length), dtype=np.int64), np.zeros((len(rows), length), dtype=np.int64)
        for i, (p, c) in enumerate(rows):
            seq = p + c[:-1]
            x[i, : len(seq)] = seq
            y[i, len(p) - 1 : len(seq)] = c
        return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=0.00028, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    best, best_step = math.inf, 0
    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(rng.choices(train_rows, k=24))
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps:
            model.eval()
            total, count = 0.0, 0
            with torch.inference_mode():
                for j in range(0, len(val_rows), 24):
                    x, y = get_batch(val_rows[j : j + 24])
                    total += F.cross_entropy(
                        model(x).flatten(0, 1), y.flatten(), ignore_index=0, reduction="sum"
                    ).item()
                    count += int((y != 0).sum())
            score = total / count
            if score < best:
                best, best_step = score, step
                torch.save(model.state_dict(), MODELS / "public_commands.pt")
            print(f"Public command refinement {step}/{steps}, validation suffix NLL {score:.3f}", flush=True)
    write_json(
        MODELS / "public_training.json",
        {
            "train_prefixes": len(train_rows),
            "val_prefixes": len(val_rows),
            "selected_step": best_step,
            "train_steps": steps,
            "validation_suffix_nll": best,
            "extra_observations": extra,
            "checkpoint_selection": "validation set only",
        },
    )


if __name__ == "__main__":
    train()
