"""Orthographic CPU Z-buffer of OCCT triangles, shared by training and inference."""

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np
from PIL import Image
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS


PAPER = np.array([242, 245, 246], dtype=np.uint8)


def render_input_id(shape):
    from hashlib import sha256
    from io import BytesIO
    from OCP.BinTools import BinTools, BinTools_FormatVersion

    data = BytesIO()
    BinTools.Write_s(shape, data, True, True, BinTools_FormatVersion.BinTools_FormatVersion_CURRENT)
    return sha256(data.getbuffer()).digest()


def triangles(shape):
    mesh = BRepMesh_IncrementalMesh(shape, 0.08, False, 0.21, False)
    if not mesh.IsDone():
        raise RuntimeError("OCCT tessellation failed.")
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    parts = []
    while faces.More():
        face = TopoDS.Face_s(faces.Current())
        location = TopLoc_Location()
        patch = BRep_Tool.Triangulation_s(face, location)
        if patch is None:
            raise RuntimeError("A B-rep face has no triangulation.")
        transform = location.Transformation()
        nodes = np.array(
            [patch.Node(i).Transformed(transform).Coord() for i in range(1, patch.NbNodes() + 1)]
        )
        indices = np.array([patch.Triangle(i).Get() for i in range(1, patch.NbTriangles() + 1)]) - 1
        if face.Orientation() == TopAbs_REVERSED:
            indices = indices[:, [0, 2, 1]]
        parts.append(nodes[indices])
        faces.Next()
    return np.concatenate(parts)


@dataclass
class Camera:
    axes: np.ndarray
    center: np.ndarray
    span: float


def fit_camera(meshes, azimuth=-55, elevation=36):
    a, e = radians(azimuth), radians(elevation)
    eye = np.array([cos(a) * cos(e), sin(a) * cos(e), sin(e)])
    right = np.array([-sin(a), cos(a), 0])
    axes = np.stack((right, np.cross(eye, right), eye))
    projected = np.concatenate([m.reshape(-1, 3) for m in meshes]) @ axes.T
    lo, hi = projected.min(0), projected.max(0)
    return Camera(axes, (lo + hi) / 2, max(hi[:2] - lo[:2]) * 1.15)


def conditions(mesh, camera, size, *, with_depth=False):
    points = (mesh @ camera.axes.T - camera.center) / camera.span
    points[:, :, 0] = (0.5 + points[:, :, 0]) * (size - 1)
    points[:, :, 1] = (0.5 - points[:, :, 1]) * (size - 1)
    normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-16)
    front = normals @ camera.axes[2] > 1e-6
    zbuf = np.full((size, size), -np.inf, dtype=np.float32)
    normal_map = np.zeros((size, size, 3), dtype=np.float32)
    for pts, normal in zip(points[front], normals[front]):
        lo = np.maximum(np.ceil(pts[:, :2].min(0)).astype(int), 0)
        hi = np.minimum(np.floor(pts[:, :2].max(0)).astype(int), size - 1)
        if np.any(lo > hi):
            continue
        sy, sx = slice(lo[1], hi[1] + 1), slice(lo[0], hi[0] + 1)
        yy, xx = np.ogrid[sy, sx]
        p, q, r = pts
        det = (q[1] - r[1]) * (p[0] - r[0]) + (r[0] - q[0]) * (p[1] - r[1])
        if abs(det) < 1e-10:
            continue
        wp = ((q[1] - r[1]) * (xx - r[0]) + (r[0] - q[0]) * (yy - r[1])) / det
        wq = ((r[1] - p[1]) * (xx - r[0]) + (p[0] - r[0]) * (yy - r[1])) / det
        wr = 1 - wp - wq
        z = wp * p[2] + wq * q[2] + wr * r[2]
        nearer = (wp >= -1e-7) & (wq >= -1e-7) & (wr >= -1e-7) & (z > zbuf[sy, sx])
        zbuf[sy, sx][nearer] = z[nearer]
        normal_map[sy, sx][nearer] = normal
    mask = np.isfinite(zbuf)
    depth = np.where(mask, np.clip(zbuf + 0.5, 0, 1), 0)
    mixed = np.dstack((mask, depth, normal_map * 0.5 + 0.5))
    buffers = np.rint(mixed * 255).astype(np.uint8)
    return (buffers, zbuf) if with_depth else buffers


def studio_rgb(condition):
    """Procedural supervision for a fixed satin blue-grey technical illustration."""
    mask = condition[:, :, 0] > 0
    depth = condition[:, :, 1].astype(np.float32) / 255
    normals = condition[:, :, 2:].astype(np.float32) / 127.5 - 1
    diffuse = np.maximum(0, normals @ np.array([-0.39, -0.53, 0.75]))
    rim = np.maximum(0, normals @ np.array([0.83, 0.34, 0.43])) ** 3
    light = 0.48 + 0.47 * diffuse + 0.19 * rim + 0.11 * depth
    edge = np.zeros_like(depth)
    for axis in (0, 1):
        for shift in (-1, 1):
            adj = np.roll(normals, shift, axis=axis)
            adj_mask = np.roll(mask, shift, axis=axis)
            crease = np.linalg.norm(normals - adj, axis=2)
            depth_jump = np.abs(depth - np.roll(depth, shift, axis=axis))
            edge = np.maximum(edge, np.where(adj_mask, np.clip(crease * 0.45 + depth_jump, 0, 1), 1))
    color = np.array([117, 162, 181]) * (light - 0.15 * edge)[:, :, None] + (rim * 16)[:, :, None]
    return np.where(mask[:, :, None], np.clip(color, 0, 255).astype(np.uint8), PAPER)


def save_rgb(array, path):
    Image.fromarray(array).save(path)
