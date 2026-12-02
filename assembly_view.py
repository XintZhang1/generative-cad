"""Geometry-conditioned diffusion on the solved installation, with an assembly-local camera."""

import json
import cadquery as cq
import numpy as np
from PIL import Image, ImageDraw
import torch

from assembly_constraints import location, unit
from command_lm import device_for_run
from diffusion import Denoiser, sample
from local_topology import MM_PER_M
from rendering import Camera, conditions, fit_camera, save_rgb, studio_rgb, triangles


def placed_scene(frame, moving, scene):
    if not scene:
        return [triangles(frame.wrapped)], triangles(moving.wrapped), np.eye(3)
    if scene.get("units") != "m":
        raise ValueError("Scene coordinates must use metres")
    nodes = {
        name: np.asarray(xyz, dtype=float) * MM_PER_M
        for name, xyz in scene["nodes"].items()
    }
    a, b = [nodes[k] for k in scene["support_tube"]]
    x = unit(b - a)
    up = np.array(scene["outward_hint"], dtype=float)
    z = unit(up - (up @ x) * x)
    R = np.column_stack((x, np.cross(z, x), z))
    station = scene["station"]
    if not 0 <= station <= 1:
        raise ValueError("Support station is outside the tube")
    pose = location(R, a + station * (b - a) + z * scene["offset_m"] * MM_PER_M)
    background = [triangles(frame.moved(pose).wrapped)]

    def rod(first, last, radius):
        delta = last - first
        return cq.Solid.makeCylinder(
            radius, np.linalg.norm(delta), tuple(first), tuple(unit(delta))
        )

    for start, end, radius in scene["tubes"]:
        background.append(
            triangles(rod(nodes[start], nodes[end], radius * MM_PER_M).wrapped)
        )
    for center, radius, tire in scene.get("wheels", []):
        hub = nodes[center]
        ring = cq.Solid.makeTorus(
            radius * MM_PER_M, tire * MM_PER_M, tuple(hub), (0, 1, 0)
        )
        background.append(triangles(ring.wrapped))
        for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            rim = hub + radius * MM_PER_M * np.array([np.cos(angle), 0, np.sin(angle)])
            background.append(triangles(rod(hub, rim, 1.4).wrapped))
    return background, triangles(moving.moved(pose).wrapped), R


def visible_buffers(mesh, target, camera, size):
    def crop(tris):
        xy = tris @ camera.axes[:2].T - camera.center[:2]
        return tris[
            ((xy.min(1) <= camera.span / 2) & (xy.max(1) >= -camera.span / 2)).all(1)
        ]

    buffers, depth = conditions(crop(mesh), camera, size, with_depth=True)
    _, active_depth = conditions(crop(target), camera, size, with_depth=True)
    visible = np.isfinite(active_depth) & (active_depth >= depth)
    return buffers, visible


def render_assembly(frame, moving, scene, out, models):
    background, target, basis = placed_scene(frame, moving, scene)
    mesh = np.concatenate([*background, target])
    eye = unit(basis @ np.array([0.18, -0.55, 0.84]))
    right = unit(basis[:, 0] - (basis[:, 0] @ eye) * eye)
    axes = np.stack((right, np.cross(eye, right), eye))
    points = target.reshape(-1, 3) @ axes.T
    center = (points.min(0) + points.max(0)) / 2
    near = Camera(axes, center, max(np.ptp(points, axis=0)[:2]) * 1.85)
    overview = fit_camera([mesh], azimuth=-81, elevation=12)
    far_buffer, far_mask = visible_buffers(mesh, target, overview, 384)
    near_buffer, near_mask = visible_buffers(mesh, target, near, 384)
    model = Denoiser()
    model.load_state_dict(
        torch.load(models / "diffusion.pt", map_location="cpu", weights_only=True)
    )
    model.to(device_for_run()).eval()
    overview_rgb, close_rgb = sample(model, np.stack((far_buffer, near_buffer)))
    im = Image.fromarray(overview_rgb)
    yy, xx = np.where(far_mask)
    if len(xx):
        ImageDraw.Draw(im).rectangle(
            (
                int(xx.min()) - 4,
                int(yy.min()) - 4,
                int(xx.max()) + 4,
                int(yy.max()) + 4,
            ),
            outline="#ce641f",
            width=2,
        )
    im.save(out / "overview.png")
    save_rgb(close_rgb, out / "predicted.png")
    save_rgb(studio_rgb(near_buffer), out / "near_geometry.png")
    Image.fromarray(near_mask.astype("uint8") * 255).save(out / "target_mask.png")
    data = {
        "frame": "solved installation in scene",
        "near_axes": axes.tolist(),
        "near_center_m": (center @ axes / MM_PER_M).tolist(),
        "span_m": near.span / MM_PER_M,
        "visible_target_pixels": int(near_mask.sum()),
        "conditioning": ["occupancy", "depth", "world_normals"],
        "weights": "diffusion.pt",
        "seed": 103,
    }
    (out / "camera.json").write_text(json.dumps(data, indent=2), encoding="utf8")
