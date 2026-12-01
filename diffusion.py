"""Small geometry-conditioned image diffusion model with deterministic DDIM sampling."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rendering import PAPER


def alpha(t):
    return torch.cos((t + 0.008) / 1.008 * (math.pi / 2)).square().clamp(0.0001, 0.9999)[:, None, None, None]


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(4, cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return F.silu(self.skip(x) + self.conv(x))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Block(10, 16)
        self.middle = Block(16, 32)
        self.deep = Block(32, 48)
        self.up1 = Block(80, 32)
        self.up0 = Block(48, 16)
        self.output = nn.Conv2d(16, 3, 1)

    def forward(self, noisy, condition, t):
        clock = torch.stack((torch.sin(t * math.pi / 2), torch.cos(t * math.pi / 2)), 1)
        clock = clock[:, :, None, None].expand(-1, -1, *noisy.shape[2:])
        high = self.stem(torch.cat((noisy, condition, clock), 1))
        mid = self.middle(F.avg_pool2d(high, 2))
        low = self.deep(F.avg_pool2d(mid, 2))
        up = self.up1(torch.cat((F.interpolate(low, size=mid.shape[2:], mode="nearest"), mid), 1))
        up = self.up0(torch.cat((F.interpolate(up, size=high.shape[2:], mode="nearest"), high), 1))
        return self.output(up).tanh()


def image_tensor(array, device):
    return torch.as_tensor(array, device=device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


@torch.inference_mode()
def sample(model, buffers, steps=8, seed=103):
    if not 1 <= steps <= 100:
        raise ValueError("DDIM steps must be between 1 and 100.")
    device = next(model.parameters()).device
    c = image_tensor(buffers, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((len(c), 3, *c.shape[2:]), generator=gen, device=device)
    for index in range(steps, 0, -1):
        t = torch.full((len(c),), index / steps, device=device)
        x0 = model(x, c, t)
        if index > 1:
            a, b = alpha(t), alpha(t - 1 / steps)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = b.sqrt() * x0 + (1 - b).sqrt() * eps
    rgb = (x0.clamp(-1, 1) + 1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    # Composite the generated part on the exact projected silhouette.
    return np.where(buffers[:, :, :, :1] != 0, rgb, PAPER)
