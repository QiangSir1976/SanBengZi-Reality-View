"""Doc-aligned Wan block MeanFlow (SanBengZi.md §2.4 / §2.5 / §2.9).

Trains on short virtual-camera clips (5 RGB → 2 Wan latent frames), a wider
DiT (~150M), and a short-window fusion over nearby camera DINO tokens.
Live cockpit stays on the geo eight-layer until the raised ship gate clears.
"""

from __future__ import annotations

import shutil
from collections import defaultdict

import torch
import torch.nn as nn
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
from .model import ShortWindowFusion, VideoMeanFlow
from .rays import rigs


SIZE = 512
LATENT = 64
CHANNELS = 16
TUBELET = 2  # 64→32 tokens/side; T=2 keeps attn under 16GB with JVP
PIXEL_FRAMES = 5
LATENT_FRAMES = (PIXEL_FRAMES - 1) // 4 + 1  # Wan 4× temporal → 2
HIDDEN = 512
DEPTH = 16
HEADS = 8
EPOCHS = 3


def _up(image: torch.Tensor) -> torch.Tensor:
    tensor = image.float()
    if tensor.shape[-1] == SIZE and tensor.shape[-2] == SIZE:
        return tensor
    # Pack stores CHW frames; interpolate needs NCHW.
    if tensor.dim() == 3:
        return F.interpolate(tensor[None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]
    return F.interpolate(tensor, size=(SIZE, SIZE), mode="bilinear", align_corners=False)


def _clip_index(names: list[str], frames: torch.Tensor, yaw: torch.Tensor, length: int) -> list[list[int]]:
    """Consecutive same-log / same-yaw windows into the flat sample table."""
    groups: dict[tuple[str, float], list[tuple[int, int]]] = defaultdict(list)
    for index, (name, frame, angle) in enumerate(zip(names, frames.tolist(), yaw.tolist())):
        groups[(name, round(float(angle), 4))].append((int(frame), index))
    clips: list[list[int]] = []
    for rows in groups.values():
        rows.sort(key=lambda item: item[0])
        for start in range(0, len(rows) - length + 1):
            window = rows[start:start + length]
            # Require contiguous frame ids so Wan sees real motion, not jumps.
            ids = [item[0] for item in window]
            if ids[-1] - ids[0] + 1 != length:
                continue
            if any(left + 1 != right for left, right in zip(ids, ids[1:])):
                continue
            clips.append([item[1] for item in window])
    return clips


def _latent_pack_clips(image: torch.Tensor, clips: list[list[int]], codec: FrozenWanVAE, device: torch.device) -> torch.Tensor:
    path = ROOT / "outputs" / "all_local_wan_clip5.pt"
    if path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        want = [CHANNELS, LATENT, LATENT]
        if (
            int(blob["latent"].shape[0]) == len(clips)
            and int(blob["latent"].shape[1]) == LATENT_FRAMES
            and list(blob["latent"].shape[2:]) == want
        ):
            print(f"沿用 Wan 短块隐变量 {int(blob['latent'].shape[0])}×{LATENT_FRAMES}", flush=True)
            return blob["latent"]
    rows = []
    codec.eval()
    with torch.no_grad():
        for index, clip in enumerate(clips):
            frames = torch.stack([_up(image[i]) for i in clip], dim=0).to(device)  # T,3,H,W
            latent = codec.encode(frames[None]).half().cpu()  # 1,T',C,H,W
            rows.append(latent[0])
            if (index + 1) % 25 == 0 or index + 1 == len(clips):
                print(f"Wan 短块编码 {index + 1}/{len(clips)}  → {tuple(latent.shape)}", flush=True)
    packed = torch.stack(rows, 0)
    torch.save({"latent": packed, "size": SIZE, "pixel_frames": PIXEL_FRAMES}, path)
    return packed


def _score_clip(model, fuse, codec, mean, std, clips, image, yaw, photos, names, vision, photo_index, rig_of, view, shape):
    model.eval()
    fuse.eval()
    color = align = cover = spike = ground = 0.0
    device = next(model.parameters()).device
    with torch.no_grad():
        for clip in clips:
            torch.cuda.empty_cache()
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            last = clip[-1]
            stacked = torch.stack([vision[int(photo_index[i])][0] for i in clip], dim=0)[None].to(device).float()
            fused = fuse(stacked)
            _coarse, edges_fine, face_grid, face_weight = _face_pair(
                photos[int(photo_index[last]):int(photo_index[last]) + 1],
                yaw[last],
                names[last],
                rig_of,
                device,
            )
            latent = sample(
                model, shape, fused, view, noise=noise, yaw=yaw[last:last + 1].to(device),
                edges_fine=edges_fine, face_grid=face_grid, face_weight=face_weight,
            )
            video = codec.decode(latent.float() * std + mean).clamp(0, 1)
            picture = video[:, -1:]  # score the newest frame
            goal = _up(image[last:last + 1]).to(device)[:, None]
            cosine, overlap, *_rest = _location(picture, goal)
            color += float((picture - goal).abs().mean())
            align += float(cosine)
            cover += float(overlap)
            spike += _spike(picture, goal)
            ground += _bottom(picture, goal)
    model.train()
    fuse.train()
    count = max(len(clips), 1)
    return color / count, align / count, cover / count, spike / count, ground / count


def _store(model, fuse, path, score, align, cover, mean, std) -> None:
    cfg = Config(
        image_size=SIZE,
        frames=LATENT_FRAMES,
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
        "fuse": {key: value.detach().cpu() for key, value in fuse.state_dict().items()},
        "mean": mean.detach().cpu(),
        "std": std.detach().cpu(),
        "codec_kind": "wan",
        "codec_arch": "wan21",
        "mean_ready": False,
        "scene_model": True,
        "pixel_frames": PIXEL_FRAMES,
        "latent_frames": LATENT_FRAMES,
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

    clips = _clip_index(names, frames, yaw, PIXEL_FRAMES)
    if not clips:
        raise RuntimeError("没有足够的连续帧短块，无法按文档训 Wan 视频潜块")
    print(f"短块样本 {len(clips)}  （每块 {PIXEL_FRAMES} 帧 → 潜 {LATENT_FRAMES}）", flush=True)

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
    wan_path = ROOT / "outputs" / "sbzrv_mean_wan_block.pt"
    geo_backup = ROOT / "outputs" / "sbzrv_mean_run_geo.pt"
    if live_path.is_file():
        probe = torch.load(live_path, map_location="cpu", weights_only=False)
        if probe.get("codec_kind") != "wan" and probe.get("mean_ready") and not geo_backup.is_file():
            shutil.copy(live_path, geo_backup)
            print(f"已备份几何权重 {geo_backup.name}", flush=True)

    codec = FrozenWanVAE().to(device).eval()
    latents = _latent_pack_clips(image, clips, codec, device)
    torch.cuda.empty_cache()

    model = VideoMeanFlow(
        hidden=HIDDEN,
        depth=DEPTH,
        heads=HEADS,
        frames=LATENT_FRAMES,
        latent_channels=CHANNELS,
        latent_size=LATENT,
        tubelet=TUBELET,
        vision_dim=768,
    ).to(device)
    fuse = ShortWindowFusion(768, layers=2, heads=4).to(device)

    resume = False
    if wan_path.is_file():
        previous = torch.load(wan_path, map_location="cpu", weights_only=False)
        own = model.state_dict()
        taken = {
            key: value for key, value in previous.get("model", {}).items()
            if key in own and own[key].shape == value.shape
        }
        if taken:
            model.load_state_dict(taken, strict=False)
            resume = True
            print(f"接上 Wan 短块权重 {len(taken)}", flush=True)
        if previous.get("fuse"):
            fuse.load_state_dict(previous["fuse"], strict=False)

    mean = torch.zeros(1, 1, CHANNELS, 1, 1, device=device)
    std = torch.ones(1, 1, CHANNELS, 1, 1, device=device)
    for name, param in model.named_parameters():
        keep = name.startswith((
            "blocks.", "vision.", "patch.", "time.", "view.", "yaw_proj.", "final",
            "grad_embed.", "fine_camera.", "face.", "smooth.",
        ))
        param.requires_grad_(keep and not name.endswith(".camera"))
    for param in fuse.parameters():
        param.requires_grad_(True)

    with torch.no_grad():
        if float(model.fine_camera.weight.detach().abs().mean()) < 0.01:
            torch.nn.init.normal_(model.fine_camera.weight, std=0.02)
        if not resume:
            torch.nn.init.normal_(model.patch.weight, std=0.02)
            if model.patch.bias is not None:
                torch.nn.init.zeros_(model.patch.bias)
            torch.nn.init.normal_(model.final.weight, std=0.02)
            if model.final.bias is not None:
                torch.nn.init.zeros_(model.final.bias)
            model.smooth.gain.fill_(0.05)
            for block in model.blocks:
                if float(block.cross_geo.proj.weight.detach().abs().mean()) < 1e-6:
                    torch.nn.init.normal_(block.cross_geo.proj.weight, std=0.02)
                    if block.cross_geo.proj.bias is not None:
                        torch.nn.init.zeros_(block.cross_geo.proj.bias)

    head = []
    trunk = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("patch.", "final")):
            head.append(param)
        else:
            trunk.append(param)
    fuse_params = [param for param in fuse.parameters() if param.requires_grad]
    params_m = (sum(p.numel() for p in head) + sum(p.numel() for p in trunk) + sum(p.numel() for p in fuse_params)) / 1e6
    print(
        f"训练参数 {params_m:.2f}M  头 1e-4 / 干 2e-5  {EPOCHS}轮  "
        f"Wan {CHANNELS}×{LATENT}×T{LATENT_FRAMES}  DiT {HIDDEN}×{DEPTH}",
        flush=True,
    )
    opt = torch.optim.AdamW(
        [
            {"params": trunk + fuse_params, "lr": 2e-5},
            {"params": head, "lr": 1e-4},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    trained = head + trunk + fuse_params

    hold_clips = [clips[i] for i in torch.linspace(0, len(clips) - 1, min(8, len(clips))).round().long().tolist()]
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
    model.time_slot = None
    view = torch.zeros(1, dtype=torch.long, device=device)
    shape = (1, LATENT_FRAMES, CHANNELS, LATENT, LATENT)

    base_color, base_align, base_cover, base_spike, base_ground = _score_clip(
        model, fuse, codec, mean, std, hold_clips, image, yaw, photos_unique, names,
        vision_unique, photo_index, rig_of, view, shape,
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
    best_state = {
        "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "fuse": {key: value.detach().cpu().clone() for key, value in fuse.state_dict().items()},
    }

    def _rank(align_value, cover_value, color_value):
        return align_value + 3.0 * cover_value - 4.0 * max(0.0, color_value - 0.08)

    best_rank = _rank(base_align, base_cover, base_color)
    count = len(clips)
    steps = EPOCHS * count
    order = torch.randperm(count)
    for step in range(1, steps + 1):
        if (step - 1) % count == 0:
            order = torch.randperm(count)
        model.train()
        fuse.train()
        choice = int(order[(step - 1) % count])
        clip = clips[choice]
        last = clip[-1]
        target_video = torch.stack([_up(image[i]) for i in clip], dim=0).to(device)[None]  # 1,T,3,H,W
        target_latent = latents[choice:choice + 1].to(device).float()
        yaw_t = yaw[last:last + 1].to(device)
        stacked = torch.stack([vision_unique[int(photo_index[i])][0] for i in clip], dim=0)[None].to(device).float()
        vision = fuse(stacked)
        _coarse, edges_fine, face_grid, face_weight = _face_pair(
            photos_unique[int(photo_index[last]):int(photo_index[last]) + 1],
            yaw[last], names[last], rig_of, device,
        )
        cond = dict(yaw=yaw_t, edges_fine=edges_fine, face_grid=face_grid, face_weight=face_weight)
        flow, _flow_raw = meanflow_loss(model, target_latent, vision, view, data_proportion=0.75, **cond)
        end, _end_raw, pred = endpoint_loss(model, target_latent, vision, view, **cond)
        # 16GB: keep grads in latent. Wan video decode stays eval-only (tiling + JVP OOM).
        dx = (pred[..., :, 1:] - pred[..., :, :-1]) - (target_latent[..., :, 1:] - target_latent[..., :, :-1])
        dy = (pred[..., 1:, :] - pred[..., :-1, :]) - (target_latent[..., 1:, :] - target_latent[..., :-1, :])
        latent_edge = dx.abs().mean() + dy.abs().mean()
        tempo = pred.new_zeros(())
        if pred.shape[1] > 1:
            tempo = (pred[:, 1:] - pred[:, :-1]).abs().mean() * 0.15
        loss = 1.0 * flow + 2.5 * end + 1.5 * latent_edge + tempo
        pixel = end.detach()
        signed = latent_edge.detach()
        cover_loss = latent_edge.detach()
        hold = tempo.detach() if torch.is_tensor(tempo) else pred.new_zeros(())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            opened = model.blocks[0].cross_geo.proj.weight.grad
            print(f"几何梯度 {0.0 if opened is None else float(opened.norm()):.4f}", flush=True)
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        opt.step()
        if step % 50 != 0 and step != steps:
            continue
        score, align, cover, spike, ground = _score_clip(
            model, fuse, codec, mean, std, hold_clips, image, yaw, photos_unique, names,
            vision_unique, photo_index, rig_of, view, shape,
        )
        print(
            f"Wan短块 {step}/{steps}  轮 {(step - 1) // count + 1}/{EPOCHS}  "
            f"流 {float(flow):.4f}  端点 {float(end):.4f}  批颜色 {float(pixel):.4f}  "
            f"签边 {float(signed):.3f}  软重合 {float(cover_loss):.3f}  缺边 {float(hold):.3f}  "
            f"抽查 {score:.4f}  对齐 {align:.3f}  重合 {cover:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
            flush=True,
        )
        if step >= 300 and (score > base_color + 0.05 or spike >= max(0.05, best_spike + 0.03)):
            print(f"抽查 {score:.4f}  新边 {spike:.4f}，停止", flush=True)
            break
        align_ok = best_align < 0.20 or align >= 0.20
        rank = _rank(align, cover, score)
        better = rank > best_rank + 0.005
        cover_ok = cover >= max(0.08, best_cover - 0.02)
        if spike < 0.04 and score <= base_color + 0.03 and cover_ok and align_ok and better:
            best_rank = rank
            best_color = score
            best_align = align
            best_cover = cover
            best_spike = spike
            best_ground = ground
            best_state = {
                "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "fuse": {key: value.detach().cpu().clone() for key, value in fuse.state_dict().items()},
            }
            _store(model, fuse, wan_path, score, align, cover, mean, std)
            print(f"留下 对齐 {align:.3f}  重合 {cover:.3f}", flush=True)

    model.load_state_dict(best_state["model"])
    fuse.load_state_dict(best_state["fuse"])
    model.eval()
    fuse.eval()
    score, align, cover, spike, ground = best_color, best_align, best_cover, best_spike, best_ground
    print(
        f"最终抽查 {score:.4f}  对齐 {align:.3f}  重合 {cover:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
        flush=True,
    )
    shown = []
    with torch.no_grad():
        for clip in hold_clips[:4]:
            torch.manual_seed(0)
            last = clip[-1]
            noise = torch.randn(shape, device=device)
            stacked = torch.stack([vision_unique[int(photo_index[i])][0] for i in clip], dim=0)[None].to(device).float()
            fused = fuse(stacked)
            _coarse, edges_fine, face_grid, face_weight = _face_pair(
                photos_unique[int(photo_index[last]):int(photo_index[last]) + 1],
                yaw[last], names[last], rig_of, device,
            )
            latent = sample(
                model, shape, fused, view, noise=noise, yaw=yaw[last:last + 1].to(device),
                edges_fine=edges_fine, face_grid=face_grid, face_weight=face_weight,
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, -1]
            goal = _up(image[last:last + 1])[0].to(device)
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

    _store(model, fuse, wan_path, score, align, cover, mean, std)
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
            f"Wan 短块仍未超过上线门禁（对齐 {align:.3f} 重合 {cover:.3f}），"
            f"实验权重留在 {wan_path.name}，实车仍用几何八层",
            flush=True,
        )
        return

    with torch.no_grad():
        clip = hold_clips[0]
        last = clip[-1]
        torch.manual_seed(0)
        noise = torch.randn(shape, device=device)
        stacked = torch.stack([vision_unique[int(photo_index[i])][0] for i in clip], dim=0)[None].to(device).float()
        fused = fuse(stacked)
        _coarse, edges_fine, face_grid, face_weight = _face_pair(
            photos_unique[int(photo_index[last]):int(photo_index[last]) + 1],
            yaw[last], names[last], rig_of, device,
        )
        latent = sample(
            model, shape, fused, view, noise=noise, yaw=yaw[last:last + 1].to(device),
            edges_fine=edges_fine, face_grid=face_grid, face_weight=face_weight,
        )
        picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
        bottom = picture[0, -1, :, -96:].mean(dim=(1, 2)).tolist()
    sky = bottom[2] > bottom[0] + 0.08 and bottom[2] > 0.55
    if sky:
        print("近处偏天，不上线，实验权重已留在 sbzrv_mean_wan_block.pt", flush=True)
        return

    shutil.copy(wan_path, live_path)
    saved = torch.load(live_path, map_location="cpu", weights_only=False)
    saved["mean_ready"] = True
    torch.save(saved, live_path)
    torch.save(saved, ROOT / "outputs" / "sbzrv_mean.pt")
    print("已上线 Wan 短块均值流 sbzrv_mean_run.pt / sbzrv_mean.pt", flush=True)


if __name__ == "__main__":
    main()
