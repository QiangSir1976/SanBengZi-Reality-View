"""Chase camera on a circle around the vehicle, colored from all seven cameras.

Yaw 0 looks forward from behind the car. Yaw increases toward the left.
This is the supervision for the scene model. The live view does not call it.
"""

from __future__ import annotations

import math

import numpy as np

from .av2 import _sample
from .render import _basis

GROUND_Z = -0.33


def rig(yaw: float) -> tuple[np.ndarray, np.ndarray, float]:
    yaw = float(yaw)
    eye = np.array((-11.0 * math.cos(yaw), 11.0 * math.sin(yaw), 12.0), dtype=np.float64)
    forward = np.array((math.cos(yaw), -math.sin(yaw), -0.16), dtype=np.float64)
    forward /= np.linalg.norm(forward)
    target = eye + forward * 70.0
    return eye, target, 32.0


def _rays(eye, target, fov: float, size: int):
    rotation, eye_v = _basis(eye, target)
    focal = (size * 0.5) / math.tan(math.radians(fov) * 0.5)
    axis = np.arange(size, dtype=np.float32)
    uu, vv = np.meshgrid(axis, axis, indexing="xy")
    dirs = np.stack(((uu - size * 0.5) / focal, (vv - size * 0.5) / focal, np.ones_like(uu)), -1)
    dirs = dirs @ np.asarray(rotation, dtype=np.float32)
    dirs = dirs / np.clip(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-6, None)
    return dirs.astype(np.float64), np.asarray(eye_v, dtype=np.float64)


def _paint_directions(dirs, photos, cameras, sky):
    color = np.broadcast_to(sky, dirs.shape).copy()
    score = np.full(dirs.shape[:2], -1.0, dtype=np.float32)
    for photo, camera in zip(photos, cameras):
        local = dirs @ np.asarray(camera["R"], dtype=np.float64)
        depth = local[..., 2]
        scale = np.clip(depth, 1e-3, None)
        u = camera["fx"] * local[..., 0] / scale + camera["cx"]
        v = camera["fy"] * local[..., 1] / scale + camera["cy"]
        inside = (
            (depth > 0.35)
            & (u >= 2.0) & (u < camera["width"] - 3.0)
            & (v >= 2.0) & (v < camera["height"] * 0.78)
        )
        align = (depth / np.clip(np.linalg.norm(local, axis=-1), 1e-6, None)).astype(np.float32)
        take = inside & (align > score)
        if not np.any(take):
            continue
        color[take] = _sample(photo, u[take], v[take]).astype(np.float32)
        score[take] = align[take]
    return color, score > 0.0


def _paint_ground(dirs, eye, photos, cameras, sky):
    travel = (GROUND_Z - eye[2]) / np.where(dirs[..., 2] < -0.02, dirs[..., 2], np.nan)
    hit = eye + travel[..., None] * dirs
    flat = np.nan_to_num(hit.reshape(-1, 3), nan=0.0)
    color = np.zeros((flat.shape[0], 3), dtype=np.float32)
    best = np.full(flat.shape[0], np.inf, dtype=np.float32)
    seen = np.zeros(flat.shape[0], dtype=bool)
    for photo, camera in zip(photos, cameras):
        local = (flat - camera["t"]) @ camera["R"]
        depth = local[:, 2]
        scale = np.clip(depth, 1e-3, None)
        u = camera["fx"] * local[:, 0] / scale + camera["cx"]
        v = camera["fy"] * local[:, 1] / scale + camera["cy"]
        inside = (
            (depth > 0.8)
            & (u >= 2.0) & (u < camera["width"] - 3.0)
            & (v >= 2.0) & (v < camera["height"] * 0.78)
        )
        take = inside & (depth < best)
        if not np.any(take):
            continue
        color[take] = _sample(photo, u[take], v[take]).astype(np.float32)
        best[take] = depth[take]
        seen[take] = True
    color = color.reshape(dirs.shape[0], dirs.shape[1], 3)
    seen = seen.reshape(dirs.shape[:2])
    usable = np.isfinite(travel) & (travel > 1.0) & (travel < 55.0) & seen
    image = np.broadcast_to(np.asarray(sky, dtype=np.float32), color.shape).copy()
    image[usable] = color[usable]
    return image, usable


def render(photos, cameras, yaw: float, size: int = 256, sky=None) -> np.ndarray:
    eye, target, fov = rig(yaw)
    dirs, eye_v = _rays(eye, target, fov, size)
    if sky is None:
        sky = np.median(photos[0][:80].reshape(-1, 3), axis=0).astype(np.float32)
    image, _seen = _paint_directions(dirs, photos, cameras, sky)
    return np.clip(image, 0.0, 1.0).astype(np.float32)
