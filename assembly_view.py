"""Geometry-conditioned diffusion on the solved installation, with an assembly-local camera."""

import json
import cadquery as cq
import numpy as np
from PIL import Image, ImageDraw
import torch

from assembly_constraints import location, unit
from command_lm import device_for_run
from diffusion import Denoiser, sample
from kernel import write_step
from local_topology import LIMIT_M, MM_PER_M, check_domain
from rendering import Camera, conditions, fit_camera, save_rgb, studio_rgb, triangles


def placed_scene(frame, moving, seat, scene):
    seat_axes = np.asarray(seat["axes"])
    if not scene:
        return [], frame, moving, seat_axes
    if scene.get("units") != "m":
        raise ValueError("Scene coordinates must use metres")
    nodes = {}
    for name, xyz in scene["nodes"].items():
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.all(
            np.isfinite(point) & (np.abs(point) <= LIMIT_M)
        ):
            raise ValueError("Scene node is outside the metre coordinate domain")
        nodes[name] = point * MM_PER_M
    a, b = [nodes[k] for k in scene["support_tube"]]
    x = unit(b - a)
    up = np.array(scene["outward_hint"], dtype=float)
    z = unit(up - (up @ x) * x)
    R = np.column_stack((x, np.cross(z, x), z))
    station = scene["station"]
    if not 0 <= station <= 1:
        raise ValueError("Support station is outside the tube")
    anchor = a + station * (b - a)
    if "seat_offset_m" in scene:
        rotation = R @ seat_axes.T
        seat_center = np.asarray(seat["center_m"]) * MM_PER_M
        pose = location(
            rotation,
            anchor + z * scene["seat_offset_m"] * MM_PER_M - rotation @ seat_center,
        )
    else:
        pose = location(R, anchor + z * scene["offset_m"] * MM_PER_M)
        R = R @ seat_axes
    components = []

    def rod(first, last, radius):
        delta = last - first
        return cq.Solid.makeCylinder(
            radius, np.linalg.norm(delta), tuple(first), tuple(unit(delta))
        )

    for start, end, radius in scene["tubes"]:
        components.append(rod(nodes[start], nodes[end], radius * MM_PER_M))
    for center, radius, tire in scene.get("wheels", []):
        hub = nodes[center]
        ring = cq.Solid.makeTorus(
            radius * MM_PER_M, tire * MM_PER_M, tuple(hub), (0, 1, 0)
        )
        components.append(ring)
        spokes = scene.get("spokes", {"count": 12, "radius_m": 0.0014})
        for angle in np.linspace(0, 2 * np.pi, spokes["count"], endpoint=False):
            rim = hub + radius * MM_PER_M * np.array([np.cos(angle), 0, np.sin(angle)])
            components.append(rod(hub, rim, spokes["radius_m"] * MM_PER_M))
    return components, frame.moved(pose), moving.moved(pose), R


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


def render_assembly(frame, moving, seat, scene, out, models):
    background, mounted_frame, mounted_part, basis = placed_scene(
        frame, moving, seat, scene
    )
    target = triangles(check_domain(mounted_part.wrapped))
    mesh = np.concatenate(
        [
            *(triangles(check_domain(s.wrapped)) for s in [*background, mounted_frame]),
            target,
        ]
    )
    write_step(
        cq.Compound.makeCompound([mounted_frame, mounted_part]).wrapped,
        out / "assembly.step",
    )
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
