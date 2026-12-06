"""Train the eight-layer mean flow on the full local set.

Camera features enter only through cross-attention. Facing lifts DINO
tokens onto the virtual-camera grid as the unified condition C. The loss
follows color, horizontal cover, and the new-edge rate.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder
from .fit_flow import _bottom, _grads, _spike, _unit
from .forward_demo import RING, _nearest, _stamps
from .infer import sample
from .model import ray_edges
from .rays import compose, facing, project_square, rigs, square_tensor


def _facing(yaw, name, rig_of, side=64):
    grid, weight = facing(float(yaw), rig_of[name], side=side, pitch=0.0)
    grid = torch.nan_to_num(grid, nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0)
    weight = torch.nan_to_num(weight, nan=0.0, posinf=0.0, neginf=0.0)
    return grid, weight


def _edge_pair(photos, yaw, name, rig_of, device):
    sheet = _unit(photos, device)
    grid, weight = _facing(yaw, name, rig_of, 64)
    fine_grid, fine_weight = _facing(yaw, name, rig_of, 128)
    return ray_edges(sheet, grid, weight), ray_edges(sheet, fine_grid, fine_weight), grid, weight


def _project(yaw, name, rig_of):
    parts = project_square(float(yaw), 0.0, rig_of[name], size=128)
    packed = []
    for part in parts:
        part = torch.nan_to_num(part, nan=0.0, posinf=0.0, neginf=0.0)
        if part.shape[-1] == 2:
            part = part.clamp(-2.0, 2.0)
        packed.append(part)
    return tuple(packed)


def _encode(photos, names, frames, device):
    encoder = DinoV2Encoder().to(device).eval()
    cache = {}
    rows = []
    with torch.no_grad():
        for name, frame, sheet in zip(names, frames, photos):
            key = (name, int(frame))
            if key not in cache:
                image = _unit(sheet, device)
                cache[key] = encoder.forward_images(image, pooled=False).half().cpu()
                print(f"编码 {len(cache)}", flush=True)
            rows.append(cache[key].reshape(-1, cache[key].shape[-1]))
    del encoder
    torch.cuda.empty_cache()
    return torch.stack(rows, 0)[:, None]


def _location(pred, goal):
    px, py = _grads(pred)
    tx, ty = _grads(goal)
    num = (px * tx).sum() + (py * ty).sum()
    den = px.pow(2).sum().sqrt() * tx.pow(2).sum().sqrt() + py.pow(2).sum().sqrt() * ty.pow(2).sum().sqrt()
    cosine = num / den.clamp_min(1e-8)
    made = px.pow(2).mean(1)
    want = tx.pow(2).mean(1)
    level = torch.quantile(want.detach().flatten(), 0.99)
    hit = want > level
    cover = ((made > level) & hit).float().sum() / hit.float().sum().clamp_min(1)
    weight_x = tx.abs().detach()
    weight_y = ty.abs().detach()
    weight_x = weight_x / weight_x.mean().clamp_min(1e-6)
    weight_y = weight_y / weight_y.mean().clamp_min(1e-6)
    located = (weight_x * (px - tx).abs()).mean() + (weight_y * (py - ty).abs()).mean()
    calm_x = weight_x < weight_x.median()
    calm_y = weight_y < weight_y.median()
    flat = (px.abs() * calm_x).mean() + (py.abs() * calm_y).mean()
    excess_x = (px.abs() - tx.abs()).clamp_min(0)
    excess_y = (py.abs() - ty.abs()).clamp_min(0)
    cut = (excess_x * calm_x).mean() + (excess_y * calm_y).mean()
    want_x = tx.pow(2).mean(1)
    want_y = ty.pow(2).mean(1)
    short_x = (want_x.detach() - px.pow(2).mean(1)).clamp_min(0)
    short_y = (want_y.detach() - py.pow(2).mean(1)).clamp_min(0)
    mark_x = want_x > torch.quantile(want_x.detach().flatten(), 0.99)
    mark_y = want_y > torch.quantile(want_y.detach().flatten(), 0.99)
    hold = 0.5 * (
        (short_x * mark_x).sum() / mark_x.sum().clamp_min(1)
        + (short_y * mark_y).sum() / mark_y.sum().clamp_min(1)
    )
    column_made = px.abs().mean(dim=1).mean(dim=-2)
    column_want = tx.abs().mean(dim=1).mean(dim=-2)
    column_excess = (column_made - column_want).clamp_min(0)
    column = column_excess.topk(8, dim=-1).values.mean()
    return cosine, cover, located, flat, cut, hold, column


def _strong_mask(goal_g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Channel-averaged gradient energy above its own 99th percentile."""
    want = goal_g.detach().pow(2).mean(1, keepdim=True)
    level = torch.quantile(want.flatten(), 0.99)
    return want > level, level


def _wide_edge(pred, goal) -> torch.Tensor:
    """Signed gradient error on every pixel, weighted by the target edge strength."""
    px, py = _grads(pred)
    tx, ty = _grads(goal)
    total = pred.new_zeros(())
    for pred_g, goal_g in ((px, tx), (py, ty)):
        weight = goal_g.detach().abs().mean(1, keepdim=True)
        weight = weight / weight.mean().clamp_min(1e-6)
        total = total + (weight * (pred_g - goal_g.detach()).abs()).mean()
    return total


def _signed_edge(pred, goal) -> torch.Tensor:
    """Absolute error of the signed gradient on the target's strong edges."""
    px, py = _grads(pred)
    tx, ty = _grads(goal)
    total = pred.new_zeros(())
    for pred_g, goal_g in ((px, tx), (py, ty)):
        hit, _level = _strong_mask(goal_g)
        if int(hit.sum()) == 0:
            total = total + pred.float().sum() * 0
            continue
        diff = (pred_g - goal_g.detach()).abs()
        total = total + (diff * hit).sum() / hit.sum().clamp_min(1) / pred_g.shape[1]
    return total


def _align_loss(pred, goal) -> torch.Tensor:
    """One minus the reported gradient cosine. Direction only, scale stays put."""
    px, py = _grads(pred)
    tx, ty = _grads(goal)
    num = (px * tx.detach()).sum() + (py * ty.detach()).sum()
    den = (
        px.pow(2).sum().sqrt() * tx.detach().pow(2).sum().sqrt()
        + py.pow(2).sum().sqrt() * ty.detach().pow(2).sum().sqrt()
    )
    return 1 - num / den.clamp_min(1e-8)


def _soft_cover(pred, goal) -> torch.Tensor:
    """Signed shortfall of the horizontal gradient. Slope stays 1 until the cover line."""
    px, _py = _grads(pred)
    tx, _ty = _grads(goal)
    hit, level = _strong_mask(tx)
    if int(hit.sum()) == 0:
        return pred.float().sum() * 0
    proj = (px * tx.detach().sign()).mean(1, keepdim=True)
    thresh = level.detach().sqrt().clamp_min(1e-4)
    return (thresh - proj).clamp_min(0)[hit].mean()


def _soft_spike(pred, goal) -> torch.Tensor:
    """Soft version of the horizontal luminance new-edge rate."""
    gray_p = pred.float().mean(dim=-3, keepdim=True)
    gray_g = goal.float().mean(dim=-3, keepdim=True)
    made = (gray_p[..., :, 1:] - gray_p[..., :, :-1]).abs()
    want = (gray_g[..., :, 1:] - gray_g[..., :, :-1]).abs().detach()
    level = torch.quantile(want.flatten(), 0.99).clamp_min(1e-4)
    calm = want < level * 0.25
    soft = torch.sigmoid((made - level) / (level * 0.05))
    return (soft * calm.float()).mean()


def _shortfall(pred_g, goal_g):
    """Energy still missing wherever the target's strongest edges have not cleared the cover line."""
    made = pred_g.pow(2).mean(1)
    want = goal_g.detach().pow(2).mean(1)
    level = torch.quantile(want.flatten(), 0.99)
    missing = (want > level) & (made < level)
    short = (level - made).clamp_min(0)
    return (short * missing).sum() / missing.float().sum().clamp_min(1)


def _calm_excess(pred, goal):
    """Gradient energy above the strong-edge line where the target is quiet."""
    gray_p = pred.float().mean(dim=-3, keepdim=True)
    gray_g = goal.float().mean(dim=-3, keepdim=True)
    total = pred.new_zeros(())
    for axis in (-1, -2):
        made = gray_p.diff(dim=axis).abs()
        want = gray_g.diff(dim=axis).abs().detach()
        level = torch.quantile(want.flatten(), 0.99)
        calm = want < level * 0.25
        total = total + ((made - level).clamp_min(0) * calm).mean()
    return total


def _store(source, model, path, score, align, cover) -> None:
    payload = dict(source)
    config = dict(payload["config"])
    config["depth"] = len(model.blocks)
    payload["config"] = config
    payload["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload["mean_ready"] = False
    payload["scene_model"] = True
    payload["mean_edge"] = cover
    payload["mean_align"] = align
    payload["mean_color"] = score
    payload["local_depth"] = 0
    torch.save(payload, path)


def _yaw_bins(yaw: torch.Tensor) -> list[float]:
    bins = []
    for value in sorted(float(item) for item in yaw):
        if not bins or abs(value - bins[-1]) > 0.05:
            bins.append(value)
    return bins


_HAVE: dict[tuple[str, str], list[int]] = {}


def _have(log: str, camera: str) -> list[int]:
    key = (log, camera)
    if key not in _HAVE:
        folder = ROOT / "data" / "av2" / log / "cameras" / camera
        _HAVE[key] = sorted(int(path.stem) for path in folder.glob("*.jpg"))
    return _HAVE[key]


def _camera_stamp(log: str, camera: str, stamp: int):
    have = _have(log, camera)
    if not have:
        return None
    try:
        return _nearest(have, stamp)
    except RuntimeError:
        return None


def _local_frames() -> list[tuple[str, int]]:
    rows = []
    root = ROOT / "data" / "av2"
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (folder / "front_stamps.txt").is_file():
            continue
        stamps = _stamps(folder.name, "front")
        for index, stamp in enumerate(stamps):
            if all(_camera_stamp(folder.name, camera, stamp) is not None for camera in RING):
                rows.append((folder.name, index))
    return rows


def _read_views(log: str, frame: int):
    import cv2

    stamp = _stamps(log, "front")[int(frame)]
    fulls = []
    squares = []
    folder = ROOT / "data" / "av2" / log / "cameras"
    for camera in RING:
        picked = _camera_stamp(log, camera, stamp)
        path = folder / camera / f"{picked}.jpg"
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"读不到相机画面 {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb)
        fulls.append(image)
        squares.append(square_tensor(image, 512))
    sheet = (torch.stack(squares, 0).clamp(0, 1) * 255).round().to(torch.uint8)
    return fulls, sheet


def _local_pack():
    """Every local camera frame, at each training yaw."""
    path = ROOT / "outputs" / "all_local.pt"
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        print(f"沿用本地样本 {int(saved['image'].shape[0])}  帧 {int(saved['photos'].shape[0])}", flush=True)
        return saved
    orbit = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    yaws = _yaw_bins(orbit["yaw"].float())
    frames = _local_frames()
    expected = len(frames) * len(yaws)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table = rigs()
    rig_of = {}
    photos = []
    images = []
    names = []
    frame_index = []
    yaw_values = []
    photo_index = []
    for frame_id, (log, frame) in enumerate(frames):
        fulls, sheet = _read_views(log, frame)
        photos.append(sheet)
        if log not in rig_of:
            rig_of[log] = {key: value.to(device) if torch.is_tensor(value) else value for key, value in table[log].items()}
        for yaw in yaws:
            picture = compose(fulls, yaw, rig_of[log], pitch=0.0).cpu().half()
            images.append(picture)
            names.append(log)
            frame_index.append(frame)
            yaw_values.append(yaw)
            photo_index.append(frame_id)
        if (frame_id + 1) % 25 == 0 or frame_id + 1 == len(frames):
            print(f"路面 {frame_id + 1}/{len(frames)}", flush=True)
    pack = {
        "log": names,
        "frame": torch.tensor(frame_index, dtype=torch.long),
        "yaw": torch.tensor(yaw_values, dtype=torch.float32),
        "image": torch.stack(images, 0),
        "photos": torch.stack(photos, 0),
        "photo_index": torch.tensor(photo_index, dtype=torch.long),
    }
    torch.save(pack, path)
    print(f"本地样本 {expected}  帧 {len(frames)}  方位 {len(yaws)}", flush=True)
    return pack


def _face_pair(photos, yaw, name, rig_of, device):
    coarse, edges_fine, grid, weight = _edge_pair(photos, yaw, name, rig_of, device)
    return coarse, edges_fine, grid.to(device), weight.to(device)


def _score(model, codec, mean, std, image, yaw, photos, names, vision, rig_of, view, shape):
    model.eval()
    color = align = cover = spike = ground = 0.0
    device = next(model.parameters()).device
    with torch.no_grad():
        for index in range(image.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            _coarse, edges_fine, face_grid, face_weight = _face_pair(
                photos[index:index + 1], yaw[index], names[index], rig_of, device,
            )
            latent = sample(
                model, shape, vision[index:index + 1].to(device).float(), view,
                noise=noise, yaw=yaw[index:index + 1].to(device), edges_fine=edges_fine,
                face_grid=face_grid, face_weight=face_weight,
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            goal = image[index:index + 1, None].to(device).float()
            cosine, overlap, *_rest = _location(picture, goal)
            color += float((picture - goal).abs().mean())
            align += float(cosine)
            cover += float(overlap)
            spike += _spike(picture, goal)
            ground += _bottom(picture, goal)
    model.train()
    count = max(image.shape[0], 1)
    return color / count, align / count, cover / count, spike / count, ground / count


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    pack = _local_pack()
    names = list(pack["log"])
    frames = pack["frame"]
    photos_unique = pack["photos"]
    photo_index = pack["photo_index"]
    seen = {}
    unique_names = []
    unique_frames = []
    for name, frame in zip(names, frames.tolist()):
        key = (name, int(frame))
        if key not in seen:
            seen[key] = len(unique_names)
            unique_names.append(name)
            unique_frames.append(int(frame))
    vision_unique = _encode(photos_unique, unique_names, unique_frames, device)
    torch.cuda.empty_cache()
    import shutil

    from .cockpit import _runtime
    from .meanflow import meanflow_loss

    source_path = ROOT / "outputs" / "sbzrv_form.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    run_path = ROOT / "outputs" / "sbzrv_mean_run.pt"
    dit_backup = ROOT / "outputs" / "sbzrv_mean_run_pre_dit40.pt"
    if run_path.is_file() and not dit_backup.is_file():
        shutil.copy(run_path, dit_backup)
        print(f"已备份 {dit_backup.name}", flush=True)
    backup = ROOT / "outputs" / "sbzrv_mean_run_before_plain.pt"
    color_backup = ROOT / "outputs" / "sbzrv_mean_run_color.pt"
    hatch_backup = ROOT / "outputs" / "sbzrv_mean_run_hatch.pt"
    if run_path.is_file() and not backup.is_file():
        shutil.copy(run_path, backup)
        print(f"已备份 {backup.name}", flush=True)
    if run_path.is_file() and not color_backup.is_file():
        shutil.copy(run_path, color_backup)
        print(f"已备份 {color_backup.name}", flush=True)
    align_backup = ROOT / "outputs" / "sbzrv_mean_run_align.pt"
    if run_path.is_file() and not hatch_backup.is_file():
        shutil.copy(run_path, hatch_backup)
        print(f"已备份 {hatch_backup.name}", flush=True)
    local_backup = ROOT / "outputs" / "sbzrv_mean_run_local.pt"
    if run_path.is_file() and not align_backup.is_file():
        shutil.copy(run_path, align_backup)
        print(f"已备份 {align_backup.name}", flush=True)
    wide_backup = ROOT / "outputs" / "sbzrv_mean_run_wide.pt"
    sign_backup = ROOT / "outputs" / "sbzrv_mean_run_sign.pt"
    if run_path.is_file() and not local_backup.is_file():
        shutil.copy(run_path, local_backup)
        print(f"已备份 {local_backup.name}", flush=True)
    if run_path.is_file() and not wide_backup.is_file():
        shutil.copy(run_path, wide_backup)
        print(f"已备份 {wide_backup.name}", flush=True)
    if run_path.is_file() and not sign_backup.is_file():
        shutil.copy(run_path, sign_backup)
        print(f"已备份 {sign_backup.name}", flush=True)
    if run_path.is_file():
        previous = torch.load(run_path, map_location="cpu", weights_only=False)
        own = model.state_dict()
        taken = {
            key: value for key, value in previous["model"].items()
            if key in own and own[key].shape == value.shape and key.startswith((
                "blocks.", "final", "vision.", "patch.", "time.", "view.", "yaw_proj.", "grad_embed.", "fine_camera.", "face.",
            ))
            and "cross_geo" not in key
            and not key.endswith("geo_scale")
            and not key.startswith("smooth.")
        }
        if taken:
            model.load_state_dict(taken, strict=False)
            print(f"接上八层权重 {len(taken)}", flush=True)
    depth_before = len(model.blocks)
    model.grow_depth(40)
    if len(model.blocks) > depth_before:
        print(f"扩层 {depth_before} → {len(model.blocks)}", flush=True)
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    for name, param in model.named_parameters():
        keep = name.startswith((
            "blocks.", "vision.", "patch.", "time.", "view.", "yaw_proj.", "final",
            "grad_embed.", "fine_camera.", "face.", "smooth.",
        ))
        param.requires_grad_(keep and not name.endswith(".camera"))
    with torch.no_grad():
        if float(model.fine_camera.weight.detach().abs().mean()) < 0.01:
            torch.nn.init.normal_(model.fine_camera.weight, std=0.02)
    trained = [param for param in model.parameters() if param.requires_grad]
    print(
        f"训练参数 {sum(param.numel() for param in trained) / 1e6:.2f}M  学习率 2e-5  "
        f"两轮  {len(model.blocks)}层  几何条件  MeanFlow",
        flush=True,
    )
    opt = torch.optim.AdamW(trained, lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0)
    image = pack["image"]
    yaw = pack["yaw"].float()
    train_ids = torch.arange(image.shape[0])
    hold_ids = train_ids[torch.linspace(0, train_ids.numel() - 1, 8).round().long()]
    print(f"训练 {int(train_ids.shape[0])}  抽查 {int(hold_ids.shape[0])}  帧 {photos_unique.shape[0]}", flush=True)
    train_i = image
    train_y = yaw
    train_f = photo_index
    hold_i = image[hold_ids]
    hold_y = yaw[hold_ids]
    hold_v = vision_unique[photo_index[hold_ids]]
    hold_photos = photos_unique[photo_index[hold_ids]]
    hold_names = [names[int(i)] for i in hold_ids.tolist()]
    table = rigs()
    rig_of = {
        name: {key: value.to(device) if torch.is_tensor(value) else value for key, value in table[name].items()}
        for name in set(names)
    }
    model.use_rays = False
    model.use_scene = False
    model.use_ray_cond = False
    model.use_local = False
    model.use_paint = False
    model.time_slot = 3
    view = torch.zeros(1, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    model.train()
    base_color, base_align, base_cover, base_spike, base_ground = _score(
        model, codec, mean, std, hold_i, hold_y, hold_photos, hold_names, hold_v, rig_of, view, shape,
    )
    print(
        f"起点颜色 {base_color:.4f}  对齐 {base_align:.3f}  重合 {base_cover:.3f}  "
        f"新边 {base_spike:.4f}  近处 {base_ground:.4f}",
        flush=True,
    )
    best_color = base_color
    best_align = base_align
    best_cover = base_cover
    best_spike = base_spike
    best_ground = base_ground
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    def _rank(align_value, cover_value, color_value):
        return align_value + 2.0 * cover_value - 4.0 * max(0.0, color_value - 0.07)

    best_rank = _rank(base_align, base_cover, base_color)
    epochs = 2
    count = int(train_ids.shape[0])
    steps = epochs * count
    order = torch.randperm(count)
    for step in range(1, steps + 1):
        if (step - 1) % count == 0:
            order = torch.randperm(count)
        model.train()
        choice = int(order[(step - 1) % count])
        target = train_i[choice:choice + 1, None].to(device).float()
        epsilon = torch.randn(shape, device=device)
        yaw_t = train_y[choice:choice + 1].to(device)
        vision = vision_unique[train_f[choice:choice + 1]].to(device).float()
        _coarse, edges_fine, face_grid, face_weight = _face_pair(
            photos_unique[train_f[choice:choice + 1]], train_y[choice], names[choice], rig_of, device,
        )
        with torch.no_grad():
            target_latent = (codec.encode(target) - mean) / std
        cond = dict(yaw=yaw_t, edges_fine=edges_fine, face_grid=face_grid, face_weight=face_weight)
        use_flow = (step % 8) == 0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if use_flow:
                flow, _flow_raw = meanflow_loss(
                    model, target_latent.float(), vision, view, data_proportion=0.75, **cond,
                )
            else:
                flow = target.new_zeros(())
            velocity = model(
                epsilon, torch.ones(1, device=device), torch.zeros(1, device=device),
                vision, view, **cond,
            )
            pred = epsilon - velocity
            decoded = codec.decode(pred.float() * std + mean)
        picture = decoded.clamp(0, 1)
        pixel = (picture - target).abs().mean()
        latent = (pred.float() - target_latent).abs().mean()
        signed = _signed_edge(decoded, target)
        wide = _wide_edge(decoded, target)
        cover_loss = _soft_cover(decoded, target)
        direction = _align_loss(picture, target)
        spike_soft = _soft_spike(decoded, target)
        quiet = (spike_soft - 0.02).clamp_min(0)
        loss = (
            1.0 * flow
            + 2.0 * pixel
            + 0.25 * latent
            + 4.0 * signed
            + 2.0 * wide
            + 4.0 * cover_loss
            + 2.0 * direction
            + 40.0 * quiet
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            opened = model.blocks[0].cross_grad.proj.weight.grad
            print(f"局部梯度 {0.0 if opened is None else float(opened.norm()):.4f}", flush=True)
            print(f"层数 {len(model.blocks)}", flush=True)
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        opt.step()
        if step % 100 != 0 and step != steps:
            continue
        score, align, cover, spike, ground = _score(
            model, codec, mean, std, hold_i, hold_y, hold_photos, hold_names, hold_v, rig_of, view, shape,
        )
        print(
            f"均值流 {step}/{steps}  轮 {(step - 1) // count + 1}/{epochs}  批颜色 {float(pixel):.4f}  "
            f"签边 {float(signed):.3f}  宽边 {float(wide):.3f}  软重合 {float(cover_loss):.3f}  "
            f"方向 {float(direction):.3f}  符号 {float(model.grad_embed.sign_gain.detach().clamp(0, 12)):.2f}  "
            f"软新边 {float(spike_soft):.4f}  "
            f"抽查 {score:.4f}  对齐 {align:.3f}  重合 {cover:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
            flush=True,
        )
        if score > base_color + 0.08 or spike >= 0.05:
            print(f"抽查 {score:.4f}  新边 {spike:.4f}，停止", flush=True)
            break
        align_ok = best_align < 0.35 or align >= 0.35
        rank = _rank(align, cover, score)
        better = rank > best_rank + 0.005
        if spike < 0.02 and score <= base_color + 0.02 and cover >= 0.02 and align_ok and better:
            best_rank = rank
            best_color = score
            best_align = align
            best_cover = cover
            best_spike = spike
            best_ground = ground
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            _store(source, model, run_path, score, align, cover)
            print(f"留下 对齐 {align:.3f}  重合 {cover:.3f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    score, align, cover, spike, ground = best_color, best_align, best_cover, best_spike, best_ground
    print(
        f"最终抽查 {score:.4f}  对齐 {align:.3f}  重合 {cover:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
        flush=True,
    )
    shown = []
    with torch.no_grad():
        for index in range(min(4, int(hold_i.shape[0]))):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            _coarse, edges_fine, face_grid, face_weight = _face_pair(
                hold_photos[index:index + 1], hold_y[index], hold_names[index], rig_of, device,
            )
            latent = sample(
                model, shape, hold_v[index:index + 1].to(device).float(), view, noise=noise,
                yaw=hold_y[index:index + 1].to(device), edges_fine=edges_fine,
                face_grid=face_grid, face_weight=face_weight,
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0]
            goal = hold_i[index].to(device).float()
            shown.append(torch.cat((picture, goal), dim=-1).cpu())
    if shown:
        strip = torch.cat(shown, dim=-2)
        array = (strip.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        out = ROOT / "outputs" / "mean_fit.png"
        tmp = out.with_suffix(".tmp.png")
        Image.fromarray(array).save(tmp)
        tmp.replace(out)
    if not (_rank(best_align, best_cover, score) > _rank(base_align, base_cover, base_color) + 0.005):
        print("没有超过这条网络的起点，文件保持原样", flush=True)
        return
    _store(source, model, run_path, score, align, cover)
    print("已保存 sbzrv_mean_run.pt", flush=True)
    bottom = None
    with torch.no_grad():
        torch.manual_seed(0)
        noise = torch.randn(shape, device=device)
        _coarse, edges_fine, face_grid, face_weight = _face_pair(
            hold_photos[:1], hold_y[0], hold_names[0], rig_of, device,
        )
        latent = sample(
            model, shape, hold_v[:1].to(device).float(), view, noise=noise,
            yaw=hold_y[:1].to(device), edges_fine=edges_fine,
            face_grid=face_grid, face_weight=face_weight,
        )
        picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
        bottom = picture[0, 0, :, -48:].mean(dim=(1, 2)).tolist()
    sky = bottom[2] > bottom[0] + 0.08 and bottom[2] > 0.55
    ready = align >= 0.35 and cover >= 0.15 and score <= 0.08 and ground <= 0.06 and spike < 0.02 and not sky
    if not ready:
        print("生成画面还不够清晰，权重未接入", flush=True)
        return
    saved = torch.load(run_path, map_location="cpu", weights_only=False)
    saved["mean_ready"] = True
    torch.save(saved, run_path)
    torch.save(saved, ROOT / "outputs" / "sbzrv_mean.pt")
    print("已保存 sbzrv_mean.pt", flush=True)
if __name__ == "__main__":
    main()
