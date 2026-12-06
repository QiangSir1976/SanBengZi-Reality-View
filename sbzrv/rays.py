"""Sample the seven full-resolution cameras along one virtual-camera ray.

The scene target is this sample. A 256 square of the whole photo keeps about
half of its edges, so the encoder has to read the original JPEG here.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .config import ROOT


_RIGS = None
GROUND_Z = -0.33


def rigs():
    global _RIGS
    if _RIGS is None:
        _RIGS = torch.load(ROOT / "outputs" / "camera_rig.pt", map_location="cpu", weights_only=False)
    return _RIGS


def align_rays(yaw: float, pitch: float, rig: dict, view_side: int = 64, patch: int = 16):
    """Directions for the generator. Queries look out of the virtual camera.

    Keys look out of each encoder patch. Both are directions, not colors.
    """
    device = rig["fx"].device
    queries = _dirs(yaw, view_side, device, pitch).reshape(1, view_side * view_side, 3)
    width = rig["width"].to(device=device, dtype=torch.float32)
    height = rig["height"].to(device=device, dtype=torch.float32)
    side = torch.minimum(width, height)
    extra = (height - side).clamp_min(0)
    x0 = (width - side) * 0.5
    y0 = extra * 0.72
    axis = torch.arange(patch, device=device, dtype=torch.float32) + 0.5
    row, col = torch.meshgrid(axis, axis, indexing="ij")
    u = x0[:, None, None] + col[None] / patch * side[:, None, None]
    v = y0[:, None, None] + row[None] / patch * side[:, None, None]
    camera = torch.stack(
        (
            (u - rig["cx"].to(device)[:, None, None]) / rig["fx"].to(device)[:, None, None],
            (v - rig["cy"].to(device)[:, None, None]) / rig["fy"].to(device)[:, None, None],
            torch.ones_like(u),
        ),
        dim=-1,
    )
    rotation = rig["R"].to(device).transpose(-1, -2)
    world = torch.einsum("gijc,gcd->gijd", camera, rotation)
    world = world / world.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return queries, world.reshape(1, -1, 3)


def _dirs(yaw: float, size: int, device, pitch: float = 0.0) -> torch.Tensor:
    """pitch is degrees above the trained look, which already aims slightly down."""
    yaw = float(yaw)
    tilt = math.atan2(-0.16, 1.0) + math.radians(float(pitch))
    eye = torch.tensor((-11.0 * math.cos(yaw), 11.0 * math.sin(yaw), 12.0), device=device)
    forward = torch.tensor(
        (math.cos(tilt) * math.cos(yaw), -math.cos(tilt) * math.sin(yaw), math.sin(tilt)),
        device=device,
    )
    forward = forward / forward.norm()
    target = eye + forward * 70.0
    forward = target - eye
    forward = forward / forward.norm()
    up = torch.tensor((0.0, 0.0, 1.0), device=device)
    right = torch.linalg.cross(forward, up)
    right = right / right.norm()
    down = torch.linalg.cross(forward, right)
    rotation = torch.stack((right, down, forward), 0)
    focal = (size * 0.5) / math.tan(math.radians(32.0) * 0.5)
    axis = torch.arange(size, device=device)
    vv, uu = torch.meshgrid(axis, axis, indexing="ij")
    dirs = torch.stack(((uu - size * 0.5) / focal, (vv - size * 0.5) / focal, torch.ones_like(uu)), -1)
    dirs = dirs @ rotation
    return dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _as_float(photo: torch.Tensor, device) -> torch.Tensor:
    if photo.dtype == torch.uint8:
        photo = photo.float().div(255.0)
    if photo.shape[-1] == 3:
        photo = photo.permute(2, 0, 1)
    return photo.to(device, non_blocking=True).float()


def _project(points, image, rig, index, device, v_scale: float = 0.78):
    height, width = image.shape[-2:]
    local = (points - rig["t"][index].to(device)) @ rig["R"][index].to(device)
    depth = local[..., 2]
    scale = depth.clamp_min(1e-3)
    u = rig["fx"][index].to(device) * local[..., 0] / scale + rig["cx"][index].to(device)
    v = rig["fy"][index].to(device) * local[..., 1] / scale + rig["cy"][index].to(device)
    inside = (
        (depth > 0.8)
        & (u >= 2.0) & (u < float(width) - 3.0)
        & (v >= 2.0) & (v < float(height) * v_scale)
    )
    grid = torch.stack((u / max(width - 1, 1) * 2 - 1, v / max(height - 1, 1) * 2 - 1), -1)
    sampled = F.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="border", align_corners=True)[0]
    return sampled, depth, inside


def gather(photos, yaw: float, rig: dict, size: int = 256, pitch: float = 0.0) -> torch.Tensor:
    """One virtual view. photos follow the ring order, each a full JPEG."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaw = float(yaw)
    dirs = _dirs(yaw, size, device, pitch)
    eye = torch.tensor((-11.0 * math.cos(yaw), 11.0 * math.sin(yaw), 12.0), device=device)
    images = [_as_float(photo, device) for photo in photos]
    score = torch.full((size, size), -1.0, device=device)
    winner = torch.zeros((size, size), dtype=torch.long, device=device)
    sheets = []
    for index, image in enumerate(images):
        height, width = image.shape[-2:]
        local = dirs @ rig["R"][index].to(device)
        depth = local[..., 2]
        scale = depth.clamp_min(1e-3)
        u = rig["fx"][index].to(device) * local[..., 0] / scale + rig["cx"][index].to(device)
        v = rig["fy"][index].to(device) * local[..., 1] / scale + rig["cy"][index].to(device)
        inside = (
            (depth > 0.35)
            & (u >= 2.0) & (u < float(width) - 3.0)
            & (v >= 2.0) & (v < float(height) * 0.78)
        )
        align = depth / local.norm(dim=-1).clamp_min(1e-6)
        grid = torch.stack((u / max(width - 1, 1) * 2 - 1, v / max(height - 1, 1) * 2 - 1), -1)
        sampled = F.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="border", align_corners=True)[0]
        sheets.append(sampled)
        better = inside & (align > score)
        score = torch.where(better, align, score)
        winner = torch.where(better, torch.full_like(winner, index), winner)
    stacked = torch.stack(sheets, 0)
    rows = torch.arange(size, device=device)[:, None]
    cols = torch.arange(size, device=device)[None, :]
    color = stacked[winner, :, rows, cols].permute(2, 0, 1)
    color = torch.where((score >= 0)[None], color, torch.zeros_like(color))
    downward = dirs[..., 2] < -0.02
    travel = torch.where(downward, (GROUND_Z - eye[2]) / dirs[..., 2].clamp(max=-1e-3), torch.zeros_like(score))
    hit = eye + travel[..., None] * dirs
    ground_depth = torch.full((size, size), 1e9, device=device)
    ground_winner = torch.zeros_like(winner)
    ground_sheets = []
    for index, image in enumerate(images):
        sampled, depth, inside = _project(hit, image, rig, index, device, v_scale=0.98)
        ground_sheets.append(sampled)
        nearer = inside & (depth < ground_depth)
        ground_depth = torch.where(nearer, depth, ground_depth)
        ground_winner = torch.where(nearer, torch.full_like(ground_winner, index), ground_winner)
    ground = torch.stack(ground_sheets, 0)[ground_winner, :, rows, cols].permute(2, 0, 1)
    on_ground = (score < 0) & downward & (travel > 1.0) & (travel < 55.0) & (ground_depth < 1e8)
    color = torch.where(on_ground[None], ground, color)
    missed = (score < 0) & ~on_ground
    sky = images[0][:, :80].reshape(3, -1).median(dim=1).values
    color = torch.where((missed & ~downward)[None], sky[:, None, None], color)
    open_ground = missed & downward
    if bool(open_ground.any()):
        road = (color[2] < color[0] + 0.05)[None]
        for row in range(1, size):
            take = open_ground[row][None] & road[:, row - 1]
            color[:, row] = torch.where(take, color[:, row - 1], color[:, row])
            road[:, row] = road[:, row] | take
    return color.clamp(0, 1)


def letterbox_shape(width: int, height: int, size: int = 256) -> tuple[int, int, int, int]:
    """Resize so the long side fits, then center it on a square canvas."""
    scale = size / max(int(width), int(height), 1)
    boxed_w = max(int(round(int(width) * scale)), 1)
    boxed_h = max(int(round(int(height) * scale)), 1)
    x0 = (size - boxed_w) // 2
    y0 = (size - boxed_h) // 2
    return boxed_w, boxed_h, x0, y0


def letterbox_image(image: torch.Tensor, size: int = 256) -> torch.Tensor:
    """CHW or HWC image onto a square. Black bars keep the camera's aspect."""
    if image.ndim != 3:
        raise ValueError("letterbox expects one image")
    if image.shape[0] != 3 and image.shape[-1] == 3:
        image = image.permute(2, 0, 1)
    if image.dtype == torch.uint8:
        image = image.float().div(255.0)
    image = image.float()
    _channels, height, width = image.shape
    boxed_w, boxed_h, x0, y0 = letterbox_shape(width, height, size)
    if max(height, width) > size:
        resized = F.interpolate(image[None], size=(boxed_h, boxed_w), mode="area")
    else:
        resized = F.interpolate(image[None], size=(boxed_h, boxed_w), mode="bilinear", align_corners=True)
    canvas = image.new_zeros(3, size, size)
    canvas[:, y0:y0 + boxed_h, x0:x0 + boxed_w] = resized[0]
    return canvas


def _into_box(u, v, inside, src_wh, full_w, full_h, size: int):
    """Full-image pixels into the letterbox grid. src_wh is (camera, 2) width, height."""
    device = u.device
    dtype = u.dtype
    src_w = src_wh[:, 0].to(device=device, dtype=dtype).clamp_min(1)
    src_h = src_wh[:, 1].to(device=device, dtype=dtype).clamp_min(1)
    widths, heights, x0s, y0s = [], [], [], []
    for width, height in src_wh.detach().cpu().tolist():
        boxed_w, boxed_h, x0, y0 = letterbox_shape(int(width), int(height), size)
        widths.append(boxed_w)
        heights.append(boxed_h)
        x0s.append(x0)
        y0s.append(y0)
    boxed_w = torch.tensor(widths, device=device, dtype=dtype)
    boxed_h = torch.tensor(heights, device=device, dtype=dtype)
    x0 = torch.tensor(x0s, device=device, dtype=dtype)
    y0 = torch.tensor(y0s, device=device, dtype=dtype)
    u_src = u * src_w[:, None, None] / full_w[:, None, None].clamp_min(1)
    v_src = v * src_h[:, None, None] / full_h[:, None, None].clamp_min(1)
    lx = u_src / src_w[:, None, None] * boxed_w[:, None, None] + x0[:, None, None]
    ly = v_src / src_h[:, None, None] * boxed_h[:, None, None] + y0[:, None, None]
    in_box = (
        (lx >= x0[:, None, None])
        & (lx < x0[:, None, None] + boxed_w[:, None, None] - 0.5)
        & (ly >= y0[:, None, None])
        & (ly < y0[:, None, None] + boxed_h[:, None, None] - 0.5)
    )
    grid = torch.stack((lx / (size - 1) * 2 - 1, ly / (size - 1) * 2 - 1), dim=-1)
    return grid, inside & in_box


def project_view(yaw: float, pitch: float, rig: dict, src_wh: torch.Tensor, size: int = 256):
    """Where each virtual pixel reads the letterboxed cameras.

    Directions and the ground plane are both returned. The view network blends
    them. Nothing here copies a pixel onto the screen.
    """
    device = rig["fx"].device
    dtype = torch.float32
    dirs = _dirs(yaw, size, device, pitch)
    eye = torch.tensor(
        (-11.0 * math.cos(float(yaw)), 11.0 * math.sin(float(yaw)), 12.0),
        device=device,
        dtype=dtype,
    )
    rotation = rig["R"].to(device=device, dtype=dtype)
    origin = rig["t"].to(device=device, dtype=dtype)
    full_w = rig["width"].to(device=device, dtype=dtype)
    full_h = rig["height"].to(device=device, dtype=dtype)
    fx = rig["fx"].to(device=device, dtype=dtype)
    fy = rig["fy"].to(device=device, dtype=dtype)
    cx = rig["cx"].to(device=device, dtype=dtype)
    cy = rig["cy"].to(device=device, dtype=dtype)
    local = torch.einsum("hwc,gcd->ghwd", dirs.to(dtype), rotation)
    depth = local[..., 2]
    scale = depth.clamp_min(1e-3)
    u = fx[:, None, None] * local[..., 0] / scale + cx[:, None, None]
    v = fy[:, None, None] * local[..., 1] / scale + cy[:, None, None]
    fade = torch.sigmoid((0.80 - v / full_h[:, None, None].clamp_min(1)) * 16.0)
    inside = (
        (depth > 0.35)
        & (u >= 2.0) & (u < full_w[:, None, None] - 3.0)
        & (v >= 2.0) & (v < full_h[:, None, None] - 3.0)
        & (fade > 0.02)
    )
    align = depth / local.norm(dim=-1).clamp_min(1e-6) * fade
    grid, valid = _into_box(u, v, inside, src_wh, full_w, full_h, size)
    down = dirs[..., 2] < -0.02
    travel = torch.where(
        down,
        (GROUND_Z - eye[2]) / dirs[..., 2].clamp(max=-1e-3),
        torch.zeros_like(dirs[..., 2]),
    )
    hit = eye + travel[..., None] * dirs.to(dtype)
    delta = hit[None] - origin[:, None, None, :]
    ground_local = torch.einsum("ghwc,gcd->ghwd", delta, rotation)
    ground_depth = ground_local[..., 2]
    ground_scale = ground_depth.clamp_min(1e-3)
    ground_u = fx[:, None, None] * ground_local[..., 0] / ground_scale + cx[:, None, None]
    ground_v = fy[:, None, None] * ground_local[..., 1] / ground_scale + cy[:, None, None]
    ground_inside = (
        down[None]
        & (travel[None] > 1.0)
        & (travel[None] < 55.0)
        & (ground_depth > 0.8)
        & (ground_u >= 2.0) & (ground_u < full_w[:, None, None] - 3.0)
        & (ground_v >= 2.0) & (ground_v < full_h[:, None, None] * 0.98)
    )
    ground_grid, ground_valid = _into_box(ground_u, ground_v, ground_inside, src_wh, full_w, full_h, size)
    near = 4.0 / ground_depth.clamp_min(0.5)
    return (
        grid[None],
        align[None],
        valid[None].float(),
        ground_grid[None],
        near[None],
        ground_valid[None].float(),
        dirs[..., 2][None].to(dtype),
    )


def _into_square(u, v, inside, full_w, full_h):
    """Full-image pixels into the square crop the encoder reads."""
    side = torch.minimum(full_w, full_h).clamp_min(1)
    x0 = (full_w - side) * 0.5
    y0 = (full_h - side).clamp_min(0) * 0.72
    su = (u - x0[:, None, None]) / side[:, None, None]
    sv = (v - y0[:, None, None]) / side[:, None, None]
    grid = torch.stack((su * 2 - 1, sv * 2 - 1), dim=-1)
    inside_square = (su > 0.0) & (su < 1.0) & (sv > 0.0) & (sv < 1.0)
    return grid, inside & inside_square


def project_square(yaw: float, pitch: float, rig: dict, size: int = 64):
    """Ray map into the seven encoder squares. A condition for the mean-flow, not a picture."""
    device = rig["fx"].device
    dtype = torch.float32
    dirs = _dirs(yaw, size, device, pitch)
    eye = torch.tensor(
        (-11.0 * math.cos(float(yaw)), 11.0 * math.sin(float(yaw)), 12.0),
        device=device,
        dtype=dtype,
    )
    rotation = rig["R"].to(device=device, dtype=dtype)
    origin = rig["t"].to(device=device, dtype=dtype)
    full_w = rig["width"].to(device=device, dtype=dtype)
    full_h = rig["height"].to(device=device, dtype=dtype)
    fx = rig["fx"].to(device=device, dtype=dtype)
    fy = rig["fy"].to(device=device, dtype=dtype)
    cx = rig["cx"].to(device=device, dtype=dtype)
    cy = rig["cy"].to(device=device, dtype=dtype)
    local = torch.einsum("hwc,gcd->ghwd", dirs.to(dtype), rotation)
    depth = local[..., 2]
    scale = depth.clamp_min(1e-3)
    u = fx[:, None, None] * local[..., 0] / scale + cx[:, None, None]
    v = fy[:, None, None] * local[..., 1] / scale + cy[:, None, None]
    fade = torch.sigmoid((0.80 - v / full_h[:, None, None].clamp_min(1)) * 16.0)
    inside = (
        (depth > 0.35)
        & (u >= 2.0) & (u < full_w[:, None, None] - 3.0)
        & (v >= 2.0) & (v < full_h[:, None, None] - 3.0)
        & (fade > 0.02)
    )
    align = depth / local.norm(dim=-1).clamp_min(1e-6) * fade
    grid, valid = _into_square(u, v, inside, full_w, full_h)
    down = dirs[..., 2] < -0.02
    travel = torch.where(
        down,
        (GROUND_Z - eye[2]) / dirs[..., 2].clamp(max=-1e-3),
        torch.zeros_like(dirs[..., 2]),
    )
    hit = eye + travel[..., None] * dirs.to(dtype)
    delta = hit[None] - origin[:, None, None, :]
    ground_local = torch.einsum("ghwc,gcd->ghwd", delta, rotation)
    ground_depth = ground_local[..., 2]
    ground_scale = ground_depth.clamp_min(1e-3)
    ground_u = fx[:, None, None] * ground_local[..., 0] / ground_scale + cx[:, None, None]
    ground_v = fy[:, None, None] * ground_local[..., 1] / ground_scale + cy[:, None, None]
    ground_inside = (
        down[None]
        & (travel[None] > 1.0)
        & (travel[None] < 55.0)
        & (ground_depth > 0.8)
        & (ground_u >= 2.0) & (ground_u < full_w[:, None, None] - 3.0)
        & (ground_v >= 2.0) & (ground_v < full_h[:, None, None] * 0.98)
    )
    ground_grid, ground_valid = _into_square(ground_u, ground_v, ground_inside, full_w, full_h)
    near = 4.0 / ground_depth.clamp_min(0.5)
    return (
        grid[None],
        align[None],
        valid[None].float(),
        ground_grid[None],
        near[None],
        ground_valid[None].float(),
        dirs[..., 2][None].to(dtype),
    )


def facing(yaw: float, rig: dict, side: int = 64, pitch: float = 0.0):
    """Which encoder cell faces each output token. Weights are features, not colors."""
    grid, align, valid, ground_grid, near, ground_valid, _down = project_square(float(yaw), float(pitch), rig, side)
    direct = align.clamp_min(0) * valid
    ground = near.clamp(0, 4) * ground_valid
    covered = direct.amax(dim=1, keepdim=True) > 1e-4
    score = torch.where(covered, direct, ground)
    chosen = torch.where(covered[..., None], grid, ground_grid)
    peak = score.amax(dim=1, keepdim=True)
    logits = score.masked_fill(score <= 0, -1e4)
    weight = torch.softmax(logits, dim=1) * (peak > 1e-4).to(logits.dtype)
    return chosen, weight


def compose(photos, yaw: float, rig: dict, size: int = 256, pitch: float = 0.0) -> torch.Tensor:
    """Soft virtual view used only as a training target.

    Cameras overlap with a smooth weight, and the ground takes over where no
    camera faces the ray. The live screen never displays this image.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaw = float(yaw)
    dirs = _dirs(yaw, size, device, pitch)
    eye = torch.tensor((-11.0 * math.cos(yaw), 11.0 * math.sin(yaw), 12.0), device=device)
    images = [_as_float(photo, device) for photo in photos]
    sheets = []
    scores = []
    valids = []
    for index, image in enumerate(images):
        height, width = image.shape[-2:]
        local = dirs @ rig["R"][index].to(device)
        depth = local[..., 2]
        scale = depth.clamp_min(1e-3)
        u = rig["fx"][index].to(device) * local[..., 0] / scale + rig["cx"][index].to(device)
        v = rig["fy"][index].to(device) * local[..., 1] / scale + rig["cy"][index].to(device)
        fade = torch.sigmoid((0.80 - v / max(height, 1)) * 16.0)
        inside = (
            (depth > 0.35)
            & (u >= 2.0) & (u < float(width) - 3.0)
            & (v >= 2.0) & (v < float(height) - 3.0)
            & (fade > 0.02)
        )
        align = depth / local.norm(dim=-1).clamp_min(1e-6) * fade
        grid = torch.stack((u / max(width - 1, 1) * 2 - 1, v / max(height - 1, 1) * 2 - 1), -1)
        sheets.append(F.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0])
        scores.append(torch.where(inside, align, torch.full_like(align, -1e4)))
        valids.append(inside)
    score = torch.stack(scores, 0)
    weight = torch.softmax(score * 5.0, dim=0)
    valid = torch.stack(valids, 0)
    none = ~valid.any(dim=0)
    weight = torch.where(none[None], torch.zeros_like(weight), weight)
    stacked = torch.stack(sheets, 0)
    direction = (weight[:, None] * stacked).sum(dim=0)
    presence = torch.sigmoid((torch.where(valid, score, torch.zeros_like(score)).amax(dim=0) - 0.35) * 8.0)
    downward = dirs[..., 2] < -0.02
    travel = torch.where(downward, (GROUND_Z - eye[2]) / dirs[..., 2].clamp(max=-1e-3), torch.zeros_like(presence))
    hit = eye + travel[..., None] * dirs
    ground_scores = []
    ground_sheets = []
    ground_valid = []
    for index, image in enumerate(images):
        sampled, depth, inside = _project(hit, image, rig, index, device, v_scale=0.98)
        usable = inside & downward & (travel > 1.0) & (travel < 55.0)
        ground_sheets.append(sampled)
        ground_scores.append(torch.where(usable, 4.0 / depth.clamp_min(0.5), torch.full_like(depth, -1e4)))
        ground_valid.append(usable)
    ground_score = torch.stack(ground_scores, 0)
    ground_weight = torch.softmax(ground_score * 3.0, dim=0)
    ground_none = ~torch.stack(ground_valid, 0).any(dim=0)
    ground_weight = torch.where(ground_none[None], torch.zeros_like(ground_weight), ground_weight)
    ground = (ground_weight[:, None] * torch.stack(ground_sheets, 0)).sum(dim=0)
    ground_gate = (1.0 - presence) * (~ground_none).float()
    sky_gate = (1.0 - presence) * ground_none.float()
    sky = images[0][:, :80].reshape(3, -1).median(dim=1).values
    color = presence[None] * direction + ground_gate[None] * ground + sky_gate[None] * sky[:, None, None]
    return color.clamp(0, 1)


def frame_tensor(image: torch.Tensor, long_side: int = 512) -> torch.Tensor:
    """Whole frame, resized. A square crop drops the side cameras."""
    if image.shape[-1] == 3:
        image = image.permute(2, 0, 1)
    if image.dtype == torch.uint8:
        image = image.float().div(255.0)
    _channels, height, width = image.shape
    scale = long_side / max(height, width)
    resized = (max(int(round(height * scale)), 1), max(int(round(width * scale)), 1))
    return F.interpolate(image[None].float(), size=resized, mode="bilinear", align_corners=False)[0]


def square_tensor(image: torch.Tensor, size: int = 512) -> torch.Tensor:
    """The same square the encoder reads, at a finer size so edges survive."""
    if image.shape[-1] == 3:
        image = image.permute(2, 0, 1)
    if image.dtype == torch.uint8:
        image = image.float().div(255.0)
    channels, height, width = image.shape
    side = min(height, width)
    x0 = (width - side) // 2
    y0 = int((height - side) * 0.72) if height > side else 0
    image = image[:, y0:y0 + side, x0:x0 + side].float()
    return F.interpolate(image[None], size=(size, size), mode="bilinear", align_corners=False)[0]


def _frame_grid(u, v, inside, width, height, feat_h, feat_w):
    uf = u / max(width, 1.0) * feat_w
    vf = v / max(height, 1.0) * feat_h
    inside = inside & (uf >= 1.0) & (uf < feat_w - 2.0) & (vf >= 1.0) & (vf < feat_h - 2.0)
    grid = torch.stack((uf / max(feat_w - 1, 1) * 2 - 1, vf / max(feat_h - 1, 1) * 2 - 1), -1)
    return grid, inside


def warp_features(features, yaw: float, rig: dict, sizes, pitch: float = 0.0, size: int = 256) -> torch.Tensor:
    """Encode-space view. One virtual camera samples seven feature maps, not their pixels."""
    device = features[0].device
    dirs = _dirs(yaw, size, device, pitch)
    eye = torch.tensor((-11.0 * math.cos(float(yaw)), 11.0 * math.sin(float(yaw)), 12.0), device=device)
    sheets = []
    logits = []
    for index, feat in enumerate(features):
        feat_h, feat_w = feat.shape[-2:]
        src_h, src_w = sizes[index]
        local = dirs @ rig["R"][index].to(device)
        depth = local[..., 2]
        scale = depth.clamp_min(1e-3)
        u = rig["fx"][index].to(device) * local[..., 0] / scale + rig["cx"][index].to(device)
        v = rig["fy"][index].to(device) * local[..., 1] / scale + rig["cy"][index].to(device)
        width = float(src_w)
        height = float(src_h)
        inside = (depth > 0.35) & (u >= 2.0) & (u < width - 3.0) & (v >= 2.0) & (v < height * 0.78)
        grid, inside = _frame_grid(u, v, inside, width, height, feat_h, feat_w)
        sheets.append(F.grid_sample(feat[None], grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0])
        align = depth / local.norm(dim=-1).clamp_min(1e-6)
        logits.append(torch.where(inside, align / 0.12, torch.full_like(align, -30.0)))
    downward = dirs[..., 2] < -0.02
    travel = torch.where(downward, (GROUND_Z - eye[2]) / dirs[..., 2].clamp(max=-1e-3), torch.zeros(size, size, device=device))
    hit = eye + travel[..., None] * dirs
    ground_sheets = []
    ground_logits = []
    for index, feat in enumerate(features):
        feat_h, feat_w = feat.shape[-2:]
        src_h, src_w = sizes[index]
        local = (hit - rig["t"][index].to(device)) @ rig["R"][index].to(device)
        depth = local[..., 2]
        scale = depth.clamp_min(1e-3)
        u = rig["fx"][index].to(device) * local[..., 0] / scale + rig["cx"][index].to(device)
        v = rig["fy"][index].to(device) * local[..., 1] / scale + rig["cy"][index].to(device)
        width = float(src_w)
        height = float(src_h)
        inside = (depth > 0.8) & (u >= 2.0) & (u < width - 3.0) & (v >= 2.0) & (v < height * 0.98)
        grid, inside = _frame_grid(u, v, inside, width, height, feat_h, feat_w)
        ground_sheets.append(F.grid_sample(feat[None], grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0])
        near = inside & (travel > 1.0) & (travel < 55.0)
        ground_logits.append(torch.where(near, 1.5 - depth / 30.0, torch.full_like(depth, -30.0)))
    have = torch.stack(logits, 0).amax(0) > -20
    use_ground = (~have) & downward
    stacked = torch.stack(sheets, 0)
    weights = torch.stack(logits, 0)
    stacked = torch.where(use_ground[None, None], torch.stack(ground_sheets, 0), stacked)
    weights = torch.where(use_ground[None], torch.stack(ground_logits, 0), weights)
    return (stacked * torch.softmax(weights, dim=0)[:, None]).sum(0)


def blend(photos, yaw: float, rig: dict, size: int = 256, pool: int = 8, pitch: float = 0.0) -> torch.Tensor:
    """Low-resolution color field. It conditions the scene model and is not displayed."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaw = float(yaw)
    dirs = _dirs(yaw, size, device, pitch)
    images = [_as_float(photo, device) for photo in photos]
    sheets = []
    logits = []
    for index, image in enumerate(images):
        height, width = image.shape[-2:]
        local = dirs @ rig["R"][index].to(device)
        depth = local[..., 2]
        scale = depth.clamp_min(1e-3)
        u = rig["fx"][index].to(device) * local[..., 0] / scale + rig["cx"][index].to(device)
        v = rig["fy"][index].to(device) * local[..., 1] / scale + rig["cy"][index].to(device)
        inside = (
            (depth > 0.35)
            & (u >= 2.0) & (u < float(width) - 3.0)
            & (v >= 2.0) & (v < float(height) * 0.78)
        )
        align = depth / local.norm(dim=-1).clamp_min(1e-6)
        grid = torch.stack((u / max(width - 1, 1) * 2 - 1, v / max(height - 1, 1) * 2 - 1), -1)
        sampled = F.grid_sample(image[None], grid[None], mode="bilinear", padding_mode="border", align_corners=True)[0]
        sheets.append(sampled)
        logits.append(torch.where(inside, align / 0.05, torch.full_like(align, -30.0)))
    eye = torch.tensor((-11.0 * math.cos(yaw), 11.0 * math.sin(yaw), 12.0), device=device)
    downward = dirs[..., 2] < -0.02
    travel = torch.where(downward, (GROUND_Z - eye[2]) / dirs[..., 2].clamp(max=-1e-3), torch.zeros(size, size, device=device))
    hit = eye + travel[..., None] * dirs
    ground_logits = []
    ground_sheets = []
    for index, image in enumerate(images):
        sampled, depth, inside = _project(hit, image, rig, index, device, v_scale=0.98)
        near = inside & (travel > 1.0) & (travel < 55.0)
        ground_sheets.append(sampled)
        ground_logits.append(torch.where(near, 1.5 - depth / 30.0, torch.full_like(depth, -30.0)))
    have = torch.stack(logits, 0).amax(0) > -20
    use_ground = (~have) & downward
    stacked = torch.stack(sheets, 0)
    weights = torch.stack(logits, 0)
    stacked = torch.where(use_ground[None, None], torch.stack(ground_sheets, 0), stacked)
    weights = torch.where(use_ground[None], torch.stack(ground_logits, 0), weights)
    color = (stacked * torch.softmax(weights, dim=0)[:, None]).sum(0)
    valid = weights.amax(0) > -20
    sky = images[0][:, :80].reshape(3, -1).median(dim=1).values
    color = torch.where(valid[None], color, sky[:, None, None])
    small = F.avg_pool2d(color[None], kernel_size=pool, stride=pool)
    return F.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)[0].clamp(0, 1)
