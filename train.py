"""Train the symbolic command decoder and the independent geometry-conditioned image denoiser."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import numpy as np
import torch
from command_lm import MODELS, device_for_run, train as train_commands
from diffusion import Denoiser, alpha, image_tensor, sample
from prepare import DATA, read_lines, write_json
from rendering import studio_rgb


def diffusion_error(model, buffers, targets):
    total, count = 0, 0
    for i in range(0, len(buffers), 8):
        cond = buffers[i : i + 8]
        result = sample(model, cond, seed=299 + i)
        mask = cond[:, :, :, 0] > 0
        error = np.abs(result.astype(np.int16) - targets[i : i + 8].astype(np.int16))
        total += int(error[mask].sum())
        count += int(mask.sum()) * 3
    return total / count


def train_diffusion(rows, data_dir, output, device, steps):
    torch.manual_seed(1911)
    with np.load(data_dir / "views.npz") as views:
        buffers, owner = views["condition"], views["owner"]
    rgb = np.stack([studio_rgb(c) for c in buffers])
    split = np.array([rows[i]["split"] for i in owner])
    if any(not np.any(split == s) for s in ("train", "val", "test")):
        raise ValueError("Diffusion training requires nonempty train, val and test views.")
    train = split == "train"
    ctrain = image_tensor(buffers[train], device)
    xtrain = image_tensor(rgb[train], device)
    val_idx = np.flatnonzero(split == "val")
    val_idx = val_idx[np.linspace(0, len(val_idx) - 1, min(16, len(val_idx)), dtype=int)]
    model = Denoiser().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00013)
    best_score, best, selected = math.inf, None, 0
    batch = 16 if device.type == "cuda" else 8
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(xtrain), (batch,), device=device)
        clean, condition = xtrain[idx], ctrain[idx]
        t = torch.rand(len(idx), device=device)
        a = alpha(t)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * torch.randn_like(clean)
        pred = model(noisy, condition, t)
        weights = 1 + 3 * (condition[:, :1] > 0)
        loss = ((pred - clean).square() * weights).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        scheduler.step()
        if step % 150 == 0 or step == steps:
            model.eval()
            score = diffusion_error(model, buffers[val_idx], rgb[val_idx])
            if score < best_score:
                best_score, best, selected = score, deepcopy(model.state_dict()), step
            print(f"Diffusion {step}/{steps}  validation foreground MAE {score:.2f}/255", flush=True)
    model.load_state_dict(best)
    torch.save(model.cpu().state_dict(), output / "diffusion.pt")
    model.to(device).eval()
    test = split == "test"
    target_pixels = rgb[test][buffers[test, :, :, 0] > 0].astype(float)
    flat = rgb[train][buffers[train, :, :, 0] > 0].mean(0)
    return {
        "device": str(device),
        "train_steps": steps,
        "selected_step": selected,
        "ddim_steps": 8,
        "train_view_size": list(buffers.shape[1:3]),
        "train_views": int(train.sum()),
        "test_views": int(test.sum()),
        "test_foreground_rgb_mae_255": diffusion_error(model, buffers[test], rgb[test]),
        "constant_material_baseline_mae_255": float(np.abs(target_pixels - flat).mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", "commands", "image"], default="all")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=MODELS)
    parser.add_argument("--command-steps", type=int, default=1800)
    parser.add_argument("--diffusion-steps", type=int, default=750)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.model in ("all", "commands"):
        train_commands(args.command_steps, args.out)
    if args.model in ("all", "image"):
        rows = list(read_lines(args.data / "clean.jsonl"))
        result = train_diffusion(rows, args.data, args.out, device_for_run(), args.diffusion_steps)
        write_json(args.out / "diffusion_metrics.json", result)
        print(result, flush=True)
