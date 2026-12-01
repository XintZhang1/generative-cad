"""Shared-grid solid IoU via independent triangulation and oriented ray crossings."""

import numpy as np
from rendering import triangles


def common_grid(meshes, n):
    ray = np.array([0.2031, 0.3173, 0.9265])
    ray /= np.linalg.norm(ray)
    x = np.cross([0.0, 1.0, 0.0], ray)
    x /= np.linalg.norm(x)
    axes = np.stack((x, np.cross(ray, x), ray))
    bounds = np.concatenate([m.reshape(-1, 3) @ axes.T for m in meshes])
    lo, hi = bounds.min(0), bounds.max(0)
    step = np.maximum((hi - lo) / (n - 3), 1e-10)
    return axes, lo - 1.42 * step, step


def voxelize(mesh, grid, n):
    axes, origin, step = grid
    projected = (mesh @ axes.T - origin) / step
    delta = np.zeros((n, n, n + 1), dtype=np.int16)
    for tri in projected:
        a, b, c = tri
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-10:
            continue
        lo = np.maximum(np.ceil(tri[:, :2].min(0) - [0.4713, 0.5291]).astype(int), 0)
        hi = np.minimum(np.floor(tri[:, :2].max(0) - [0.4713, 0.5291]).astype(int), n - 1)
        if np.any(lo > hi):
            continue
        yy, xx = np.ogrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        xx, yy = xx + 0.4713, yy + 0.5291
        wa = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / det
        wb = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / det
        wc = 1 - wa - wb
        rows, cols = np.nonzero((wa >= 0) & (wb >= 0) & (wc >= 0))
        z = (wa * a[2] + wb * b[2] + wc * c[2])[rows, cols]
        layer = np.clip(np.ceil(z - 0.4879).astype(int), 0, n)
        delta[lo[1] + rows, lo[0] + cols, layer] += -1 if det > 0 else 1
    crossings = np.cumsum(delta, axis=2)
    if np.count_nonzero(crossings[:, :, -1]) > max(2, 0.002 * n * n):
        raise ValueError("too many open mesh rays for occupancy scoring")
    return crossings[:, :, :-1] != 0


def shape_masks(shapes, n=72):
    unique = {id(s): triangles(s) for s in {id(s): s for s in shapes}.values()}
    grid = common_grid(list(unique.values()), n)
    masks = {key: voxelize(mesh, grid, n) for key, mesh in unique.items()}
    return [masks[id(s)] for s in shapes], float(np.prod(grid[2]))


def score(a, b, cell):
    union = int(np.count_nonzero(a | b))
    if not union:
        raise ValueError("empty occupancy union")
    diff = int(np.count_nonzero(a ^ b))
    return {"solid_iou": 1.0 - diff / union, "symmetric_difference_mm3": diff * cell}
