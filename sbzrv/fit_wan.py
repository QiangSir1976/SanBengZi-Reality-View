"""Route A: single-frame Wan MeanFlow with decode grads (SanBengZi clarity path).

Resume from sbzrv_mean_wan.pt. Live geo eight-layer stays until align/cover clear
the raised ship gate. Cameras enter only as conditions.
"""

from __future__ import annotations

import shutil

import torch
import torch.nn.functional as F
from PIL import Image

from .autoencoder import FrozenWanVAE
from .config import ROOT, Config
from .fit_mean import (
    _align_loss,
    _bottom,
    _encode,
    _face_pair,
    _grads,
    _local_pack,
    _location,
    _shortfall,
    _signed_edge,
    _soft_cover,
    _soft_spike,
    _spike,
    _wide_edge,
)
from .infer import sample
from .meanflow import endpoint_loss, meanflow_loss
from .model import VideoMeanFlow
from .rays import rigs


SIZE = 512
LATENT = 64
CHANNELS = 16
TUBELET = 1
DEPTH = 8
HIDDEN = 384
HEADS = 6
EPOCHS = 4


def _up(image: torch.Tensor) -> torch.Tensor:
    tensor = image.float()
    if tensor.shape[-1] == SIZE and tensor.shape[-2] == SIZE:
        return tensor if tensor.dim() == 3 else tensor
    if tensor.dim() == 3:
        return F.interpolate(tensor[None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]
    return F.interpolate(tensor, size=(SIZE, SIZE), mode="bilinear", align_corners=False)


def _pack_latents(images: torch.Tensor, codec: FrozenWanVAE, device: torch.device) -> torch.Tensor:
    path = ROOT / "outputs" / "all_local_wan.pt"
    if path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if int(blob["latent"].shape[0]) == int(images.shape[0]) and list(blob["latent"].shape[2:]) == [CHANNELS, LATENT, LATENT]:
            print(f"沿用 Wan 隐变量 {int(blob['latent'].shape[0])}", flush=True)
            return blob["latent"]
    rows = []
    codec.eval()
    with torch.no_grad():
        for index in range(images.shape[0]):
            frame = _up(images[index]).to(device)
            if frame.dim() == 3:
                frame = frame[None, None]  # 1,1,3,H,W
            elif frame.dim() == 4:
                frame = frame[:, None]
            latent = codec.encode(frame).half().cpu()
            rows.append(latent[0])
            if (index + 1) % 50 == 0 or index + 1 == images.shape[0]:
                print(f"Wan 编码 {index + 1}/{images.shape[0]}", flush=True)
    packed = torch.stack(rows, 0)
    torch.save({"latent": packed, "size": SIZE}, path)
    return packed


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
            goal = _up(image[index:index + 1]).to(device)
            if goal.dim() == 3:
                goal = goal[None]
            goal = goal[:, None]
            cosine, overlap, *_rest = _location(picture, goal)
            color += float((picture - goal).abs().mean())
            align += float(cosine)
            cover += float(overlap)
            spike += _spike(picture, goal)
            ground += _bottom(picture, goal)
    model.train()
    count = max(image.shape[0], 1)
    return color / count, align / count, cover / count, spike / count, ground / count


def _store(model, path, score, align, cover, mean, std) -> None:
    cfg = Config(
        image_size=SIZE,
        frames=4,
        latent_channels=CHANNELS,
        latent_codec="wan",
        latent_size=LATENT,
        tubelet=TUBELET,
        hidden=HIDDEN,
        depth=len(model.blocks),
        heads=HEADS,
    )
    payload = {
        "config": cfg.__dict__,
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "mean": mean.detach().cpu(),
        "std": std.detach().cpu(),
        "codec_kind": "wan",
        "codec_arch": "wan21",
        "mean_ready": False,
        "scene_model": True,
        "mean_edge": cover,
        "mean_align": align,
        "mean_color": score,
        "local_depth": 0,
        "cruise_noise": 0.2,
        "switch_noise": 0.8,
    }
    torch.save(payload, path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    pack = _local_pack()
    names = list(pack["log"])
    frames = pack["frame"]
    photos_unique = pack["photos"]
    photo_index = pack["photo_index"]
    image = pack["image"]
    yaw = pack["yaw"].float()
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

    live_path = ROOT / "outputs" / "sbzrv_mean_run.pt"
    wan_path = ROOT / "outputs" / "sbzrv_mean_wan.pt"
    geo_backup = ROOT / "outputs" / "sbzrv_mean_run_geo.pt"
    if live_path.is_file():
        probe = torch.load(live_path, map_location="cpu", weights_only=False)
        if probe.get("codec_kind") != "wan" and probe.get("mean_ready") and not geo_backup.is_file():
            shutil.copy(live_path, geo_backup)
            print(f"已备份几何权重 {geo_backup.name}", flush=True)

    codec = FrozenWanVAE().to(device).eval()
    latents = _pack_latents(image, codec, device)
    torch.cuda.empty_cache()

    model = VideoMeanFlow(
        hidden=HIDDEN,
        depth=DEPTH,
        heads=HEADS,
        frames=4,
        latent_channels=CHANNELS,
        latent_size=LATENT,
        tubelet=TUBELET,
        vision_dim=768,
    ).to(device)
    if not wan_path.is_file():
        raise FileNotFoundError(f"路线 A 需要续训权重 {wan_path}")
    previous = torch.load(wan_path, map_location="cpu", weights_only=False)
    own = model.state_dict()
    taken = {
        key: value for key, value in previous.get("model", {}).items()
        if key in own and own[key].shape == value.shape
    }
    model.load_state_dict(taken, strict=False)
    print(f"接上 Wan 单帧续训权重 {len(taken)}  对齐 {previous.get('mean_align')}  重合 {previous.get('mean_edge')}", flush=True)

    mean = previous.get("mean", torch.zeros(1, 1, CHANNELS, 1, 1)).to(device).float()
    std = previous.get("std", torch.ones(1, 1, CHANNELS, 1, 1)).to(device).float()
    if mean.ndim != 5:
        mean = torch.zeros(1, 1, CHANNELS, 1, 1, device=device)
        std = torch.ones(1, 1, CHANNELS, 1, 1, device=device)

    for name, param in model.named_parameters():
        keep = name.startswith((
            "blocks.", "vision.", "patch.", "time.", "view.", "yaw_proj.", "final",
            "grad_embed.", "fine_camera.", "face.", "smooth.",
        ))
        param.requires_grad_(keep and not name.endswith(".camera"))

    head = []
    trunk = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("patch.", "final")):
            head.append(param)
        else:
            trunk.append(param)
    print(
        f"路线A 单帧  参数 {(sum(p.numel() for p in head) + sum(p.numel() for p in trunk)) / 1e6:.2f}M  "
        f"头 1e-4 / 干 2e-5  {EPOCHS}轮  Wan {CHANNELS}×{LATENT}  decode反传",
        flush=True,
    )
    opt = torch.optim.AdamW(
        [{"params": trunk, "lr": 2e-5}, {"params": head, "lr": 1e-4}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    trained = head + trunk

    train_ids = torch.arange(image.shape[0])
    hold_ids = train_ids[torch.linspace(0, train_ids.numel() - 1, 8).round().long()]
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
    shape = (1, 1, CHANNELS, LATENT, LATENT)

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
        return align_value + 3.0 * cover_value - 4.0 * max(0.0, color_value - 0.08)

    best_rank = _rank(base_align, base_cover, base_color)
    count = int(train_ids.shape[0])
    steps = EPOCHS * count
    order = torch.randperm(count)
    for step in range(1, steps + 1):
        if (step - 1) % count == 0:
            order = torch.randperm(count)
        model.train()
        choice = int(order[(step - 1) % count])
        target = _up(image[choice]).to(device)
        if target.dim() == 3:
            target = target[None, None]
        else:
            target = target[:, None]
        target_latent = latents[choice:choice + 1].to(device).float()
        yaw_t = yaw[choice:choice + 1].to(device)
        vision = vision_unique[photo_index[choice:choice + 1]].to(device).float()
        _coarse, edges_fine, face_grid, face_weight = _face_pair(
            photos_unique[photo_index[choice:choice + 1]], yaw[choice], names[choice], rig_of, device,
        )
        cond = dict(yaw=yaw_t, edges_fine=edges_fine, face_grid=face_grid, face_weight=face_weight)
        flow, _flow_raw = meanflow_loss(model, target_latent, vision, view, data_proportion=0.75, **cond)
        end, _end_raw, pred = endpoint_loss(model, target_latent, vision, view, **cond)
        decoded = codec.decode(pred.float() * std + mean)
        picture = decoded.clamp(0, 1)
        pixel = (picture - target).abs().mean()
        signed = _signed_edge(decoded, target)
        wide = _wide_edge(decoded, target)
        cover_loss = _soft_cover(decoded, target)
        px, py = _grads(decoded)
        tx, ty = _grads(target)
        hold = 0.5 * (_shortfall(px, tx) + _shortfall(py, ty))
        direction = _align_loss(picture, target)
        spike_soft = _soft_spike(decoded, target)
        quiet = (spike_soft - 0.02).clamp_min(0)
        loss = (
            1.0 * flow + 2.0 * end + 1.0 * pixel + 4.0 * signed + 1.5 * wide
            + 6.0 * cover_loss + 10.0 * hold + 2.0 * direction + 10.0 * quiet
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            opened = model.blocks[0].cross_geo.proj.weight.grad
            print(f"几何梯度 {0.0 if opened is None else float(opened.norm()):.4f}", flush=True)
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        opt.step()
        if step % 100 != 0 and step != steps:
            continue
        score, align, cover, spike, ground = _score(
            model, codec, mean, std, hold_i, hold_y, hold_photos, hold_names, hold_v, rig_of, view, shape,
        )
        print(
            f"路线A {step}/{steps}  轮 {(step - 1) // count + 1}/{EPOCHS}  "
            f"流 {float(flow):.4f}  端点 {float(end):.4f}  批颜色 {float(pixel):.4f}  "
            f"签边 {float(signed):.3f}  软重合 {float(cover_loss):.3f}  缺边 {float(hold):.3f}  "
            f"抽查 {score:.4f}  对齐 {align:.3f}  重合 {cover:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
            flush=True,
        )
        if step >= 500 and (score > base_color + 0.05 or spike >= max(0.05, best_spike + 0.03)):
            print(f"抽查 {score:.4f}  新边 {spike:.4f}，停止", flush=True)
            break
        align_ok = best_align < 0.20 or align >= 0.20
        rank = _rank(align, cover, score)
        better = rank > best_rank + 0.005
        cover_ok = cover >= max(0.20, best_cover - 0.02)
        if spike < 0.04 and score <= base_color + 0.03 and cover_ok and align_ok and better:
            best_rank = rank
            best_color = score
            best_align = align
            best_cover = cover
            best_spike = spike
            best_ground = ground
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            _store(model, wan_path, score, align, cover, mean, std)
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
            goal = _up(hold_i[index])
            if goal.dim() == 4:
                goal = goal[0]
            goal = goal.to(device)
            left = F.interpolate(picture[None], size=(256, 256), mode="bilinear", align_corners=False)[0]
            right = F.interpolate(goal[None], size=(256, 256), mode="bilinear", align_corners=False)[0]
            shown.append(torch.cat((left, right), dim=-1).cpu())
    if shown:
        strip = torch.cat(shown, dim=-2)
        array = (strip.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        out = ROOT / "outputs" / "mean_fit.png"
        tmp = out.with_suffix(".tmp.png")
        Image.fromarray(array).save(tmp)
        tmp.replace(out)

    _store(model, wan_path, score, align, cover, mean, std)
    accept = (
        align >= 0.42
        and cover >= 0.35
        and score <= 0.08
        and spike < 0.015
        and ground <= 0.06
        and _rank(align, cover, score) > _rank(base_align, base_cover, base_color) + 0.01
    )
    if not accept:
        print(
            f"路线A 仍未超过上线门禁（对齐 {align:.3f} 重合 {cover:.3f}），"
            f"实验权重留在 {wan_path.name}，实车仍用几何八层",
            flush=True,
        )
        return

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
        bottom = picture[0, 0, :, -96:].mean(dim=(1, 2)).tolist()
    sky = bottom[2] > bottom[0] + 0.08 and bottom[2] > 0.55
    if sky:
        print("近处偏天，不上线，实验权重已留在 sbzrv_mean_wan.pt", flush=True)
        return

    shutil.copy(wan_path, live_path)
    saved = torch.load(live_path, map_location="cpu", weights_only=False)
    saved["mean_ready"] = True
    torch.save(saved, live_path)
    torch.save(saved, ROOT / "outputs" / "sbzrv_mean.pt")
    print("已上线 Wan 均值流 sbzrv_mean_run.pt / sbzrv_mean.pt", flush=True)


if __name__ == "__main__":
    main()
