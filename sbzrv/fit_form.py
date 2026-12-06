"""Train the view synthesizer on top of a frozen one-step sample.

The mean-flow latent keeps the layout. The new head reads encoded cameras
through the virtual camera and is kept only when a held-out angle gains real
edges without growing seams.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder, patch_tokens
from .forward_demo import RING, _nearest, _stamps
from .infer import sample
from .rays import gather, rigs


def _p99(image: torch.Tensor) -> float:
    gray = image.float().mean(dim=-3)
    jump = (gray[..., :, 1:] - gray[..., :, :-1]).abs().flatten()
    return float(torch.quantile(jump, 0.99))


def _spike(picture: torch.Tensor, goal: torch.Tensor) -> float:
    made = picture.float().mean(dim=-3)
    base = goal.float().mean(dim=-3)
    extra = (made[..., :, 1:] - made[..., :, :-1]).abs() - (base[..., :, 1:] - base[..., :, :-1]).abs()
    return float((extra > 0.25).float().mean())


def _open_ring(log: str, frame_index: int):
    stamp = _stamps(log, "front")[int(frame_index)]
    tables = {name: _stamps(log, name) for name in RING}
    photos = []
    for camera in RING:
        path = ROOT / "data" / "av2" / log / "cameras" / camera / f"{_nearest(tables[camera], stamp)}.jpg"
        image = Image.open(path).convert("RGB")
        photos.append(torch.from_numpy(np.asarray(image).copy()))
    return photos


def _paint(model, latent, std, mean, codec, photos, yaw, rig):
    base = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0]
    return (base + model.form(photos, float(yaw), rig, base)).clamp(0, 1), base


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_detail.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.form.parameters():
        param.requires_grad_(True)
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    yaw = pack["yaw"].float()
    names = pack["log"]
    frames = pack["frame"]
    pixels = patch_tokens(surround.reshape(-1, 3, 256, 256)).reshape(surround.shape[0], -1, 768)
    encoder = DinoV2Encoder().to(device).eval()
    with torch.no_grad():
        flat = surround.reshape(-1, 3, 256, 256)
        fine = []
        for start in range(0, flat.shape[0], 14):
            fine.append(encoder.forward_images(flat[start:start + 14].to(device), pooled=False).cpu())
            if start % 280 == 0:
                print(f"编码 {start + 14}/{flat.shape[0]}", flush=True)
        fine = torch.cat(fine, 0).reshape(surround.shape[0], -1, fine[0].shape[-1])
    del encoder, surround
    model.time_slot = 3
    model.eval()
    view = torch.zeros(1, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    latents = []
    with torch.no_grad():
        for index in range(fine.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            latent = sample(
                model, shape, fine[index:index + 1, None].to(device), view,
                noise=noise, yaw=yaw[index:index + 1].to(device), pixels=pixels[index:index + 1, None].to(device),
            )
            latents.append(latent.cpu())
            if index == 0 or (index + 1) % 40 == 0 or index + 1 == fine.shape[0]:
                print(f"采样 {index + 1}/{fine.shape[0]}", flush=True)
    latents = torch.cat(latents, 0)
    table = rigs()
    goals = []
    sharps = []
    for index, name in enumerate(names):
        photos = _open_ring(name, int(frames[index]))
        sharp = gather(photos, float(yaw[index]), table[name]).cpu()
        sharps.append(sharp)
        goals.append(sharp)
        if index == 0 or (index + 1) % 40 == 0 or index + 1 == len(names):
            print(f"目标 {index + 1}/{len(names)}", flush=True)
    goals = torch.stack(goals)
    sharps = torch.stack(sharps)
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()

    def score(ids):
        model.eval()
        color = 0.0
        layout = 0.0
        tail_made = 0.0
        tail_wanted = 0.0
        spike = 0.0
        with torch.no_grad():
            for index in ids.tolist():
                photos = _open_ring(names[index], int(frames[index]))
                picture, _base = _paint(
                    model, latents[index:index + 1].to(device), std, mean, codec,
                    photos, yaw[index], table[names[index]],
                )
                goal = goals[index].to(device)
                color += float((picture - goal).abs().mean())
                layout += float((F.avg_pool2d(picture[None], 16) - F.avg_pool2d(goal[None], 16)).abs().mean())
                tail_made += _p99(picture)
                tail_wanted += _p99(sharps[index])
                spike += _spike(picture, goal)
        count = max(len(ids), 1)
        return {
            "color": color / count,
            "layout": layout / count,
            "p99": tail_made / max(tail_wanted, 1e-6),
            "spike": spike / count,
        }

    base = score(hold_ids)
    print(
        f"留出 {len(hold_ids)}  颜色 {base['color']:.4f}  布局 {base['layout']:.4f}  "
        f"强边比 {base['p99']:.3f}  新增边 {base['spike']:.4f}",
        flush=True,
    )
    skip = [model.form.skip.weight]
    rest = [param for name, param in model.form.named_parameters() if name != "skip.weight"]
    opt = torch.optim.AdamW(
        [{"params": skip, "lr": 3e-3}, {"params": rest, "lr": 1e-3}],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    best = base["p99"]
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 400
    for step in range(1, steps + 1):
        model.form.train()
        choice = train_ids[torch.randint(0, train_ids.shape[0], (2,))]
        loss = 0.0
        for index in choice.tolist():
            photos = _open_ring(names[index], int(frames[index]))
            picture, _base = _paint(
                model, latents[index:index + 1].to(device), std, mean, codec,
                photos, yaw[index], table[names[index]],
            )
            goal = goals[index].to(picture.device)
            loss = loss + (picture - goal).abs().mean()
            made = picture[None]
            wanted = goal[None]
            loss = loss + ((made - F.avg_pool2d(made, 5, stride=1, padding=2)) - (wanted - F.avg_pool2d(wanted, 5, stride=1, padding=2))).abs().mean()
            loss = loss + 0.5 * (F.avg_pool2d(made, 16) - F.avg_pool2d(wanted, 16)).abs().mean()
        opt.zero_grad(set_to_none=True)
        (loss / choice.shape[0]).backward()
        torch.nn.utils.clip_grad_norm_(model.form.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 40 == 0 or step == steps:
            current = score(hold_ids)
            print(
                f"结构 {step}/{steps}  颜色 {current['color']:.4f}  布局 {current['layout']:.4f}  "
                f"强边比 {current['p99']:.3f}  新增边 {current['spike']:.4f}",
                flush=True,
            )
            better = (
                current["p99"] > best + 0.08
                and current["color"] < base["color"]
                and current["layout"] <= base["layout"] + 0.01
                and current["spike"] < 0.02
                and current["p99"] < 1.05
            )
            if better:
                best = current["p99"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 4 and step >= 200:
                print("强边没有继续变清楚，停止", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    final = score(hold_ids)
    print(
        f"采用强边比 {final['p99']:.3f}  原先 {base['p99']:.3f}  颜色 {final['color']:.4f}  "
        f"布局 {final['layout']:.4f}  新增边 {final['spike']:.4f}",
        flush=True,
    )
    _strip(model, codec, mean, std, latents, yaw, names, frames, table, device, goals)
    kept = (
        final["p99"] > base["p99"] + 0.08
        and final["color"] < base["color"]
        and final["layout"] <= base["layout"] + 0.01
        and final["spike"] < 0.02
        and final["p99"] < 1.05
    )
    if not kept:
        print("结构没有把边缘变清楚，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["scene_model"] = True
    source["form_ready"] = False
    source["form_p99"] = float(final["p99"])
    torch.save(source, ROOT / "outputs" / "sbzrv_form.pt")
    print(f"已保存 {ROOT / 'outputs' / 'sbzrv_form.pt'}", flush=True)


def _strip(model, codec, mean, std, latents, yaw, names, frames, table, device, goals):
    shots = []
    dense = names[0]
    with torch.no_grad():
        for want in (0.0, math.pi / 4, math.pi / 2, math.pi):
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05:
                    continue
                photos = _open_ring(name, int(frames[index]))
                picture, _base = _paint(
                    model, latents[index:index + 1].to(device), std, mean, codec,
                    photos, yaw[index], table[name],
                )
                shots.append(picture.cpu())
                shots.append(goals[index])
                break
    if len(shots) < 2:
        return
    sheet = torch.cat(shots, dim=2)
    array = (sheet.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
    Image.fromarray(array).save(ROOT / "outputs" / "form_fit.png")


if __name__ == "__main__":
    main()
