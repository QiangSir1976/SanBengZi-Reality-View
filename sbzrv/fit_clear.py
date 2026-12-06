"""Train a residual that the scene model draws on its own frame.

The camera field is pooled to 32×32 before it reaches this layer, so a
per-pixel camera boundary cannot be copied onto the picture.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder
from .infer import sample
from .train import _highpass


def _edge(image: torch.Tensor) -> float:
    gray = image.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean()
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean()
    return float(dx + dy)


def _align(picture: torch.Tensor, goal: torch.Tensor) -> float:
    made = picture.float().mean(dim=-3, keepdim=True)
    wanted = goal.float().mean(dim=-3, keepdim=True)
    mx = made[..., :, 1:] - made[..., :, :-1]
    wx = wanted[..., :, 1:] - wanted[..., :, :-1]
    my = made[..., 1:, :] - made[..., :-1, :]
    wy = wanted[..., 1:, :] - wanted[..., :-1, :]
    num = (mx * wx).mean() + (my * wy).mean()
    den = (mx.pow(2).mean() + my.pow(2).mean()).sqrt() * (wx.pow(2).mean() + wy.pow(2).mean()).sqrt()
    return float(num / den.clamp_min(1e-6))


def _sharp(model, coarse: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
    return (coarse + model.refiner(torch.cat((coarse, rays), dim=1))).clamp(0, 1)


def _spike(picture: torch.Tensor, coarse: torch.Tensor) -> float:
    made = picture.float().mean(dim=-3)
    base = coarse.float().mean(dim=-3)
    extra = (made[..., :, 1:] - made[..., :, :-1]).abs() - (base[..., :, 1:] - base[..., :, :-1]).abs()
    return float((extra > 0.25).float().mean())


def _blue(picture: torch.Tensor) -> float:
    bottom = picture[:, :, -48:, :]
    sky = (bottom[:, 2] > bottom[:, 0] + 0.08) & (bottom[:, 2] > 0.45)
    return float(sky.float().mean())


def _corr(picture: torch.Tensor, coarse: torch.Tensor) -> float:
    made = picture.float().reshape(len(picture), -1)
    base = coarse.float().reshape(len(coarse), -1)
    made = made - made.mean(dim=1, keepdim=True)
    base = base - base.mean(dim=1, keepdim=True)
    num = (made * base).sum(dim=1)
    den = made.norm(dim=1) * base.norm(dim=1)
    return float((num / den.clamp_min(1e-6)).mean())


def _score(model, coarse, hint, image, indices):
    model.eval()
    color = 0.0
    freq = 0.0
    made = 0.0
    wanted = 0.0
    align = 0.0
    spike = 0.0
    blue = 0.0
    linked = 0.0
    with torch.no_grad():
        for start in range(0, len(indices), 8):
            choice = indices[start:start + 8]
            picture = _sharp(model, coarse[choice], hint[choice])
            goal = image[choice]
            spike += _spike(picture, coarse[choice]) * len(choice)
            blue += _blue(picture) * len(choice)
            linked += _corr(picture, coarse[choice]) * len(choice)
            color += float((picture - goal).abs().mean()) * len(choice)
            freq += float((_highpass(picture) - _highpass(goal)).abs().mean()) * len(choice)
            made += _edge(picture) * len(choice)
            wanted += _edge(goal) * len(choice)
            align += _align(picture, goal) * len(choice)
    count = max(len(indices), 1)
    return color / count, freq / count, align / count, made / max(wanted, 1e-6), spike / count, blue / count, linked / count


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
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("refiner"))
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    image = pack["image"].float().to(device)
    yaw = pack["yaw"].float()
    names = pack["log"]
    frames = pack["frame"]
    encoder = DinoV2Encoder().to(device).eval()
    model.eval()
    model.time_slot = 3
    view = torch.zeros(1, dtype=torch.long, device=device)
    coarse = []
    with torch.no_grad():
        for index in range(surround.shape[0]):
            flat = surround[index].to(device)
            tokens = encoder.forward_images(flat, pooled=False)
            tokens = tokens.reshape(1, 1, -1, tokens.shape[-1])
            torch.manual_seed(0)
            pred = sample(
                model,
                (1, 1, model.latent_channels, model.latent_size, model.latent_size),
                tokens, view, yaw=yaw[index:index + 1].to(device),
            )
            coarse.append(codec.decode(pred.float() * std + mean).clamp(0, 1)[0, 0])
            if index % 40 == 0:
                print(f"解码 {index + 1}/{surround.shape[0]}", flush=True)
    coarse = torch.stack(coarse)
    del encoder, surround
    hint, field = _hints(names, frames, yaw)
    hint = hint.to(device)
    field = field.to(device)
    drift = float(model.refiner(torch.cat((coarse[:1], hint[:1]), dim=1)).abs().mean())
    print(f"残差起点 {drift:.6f}", flush=True)
    if drift > 1e-5:
        print("残差改变了已有画面，停止", flush=True)
        return
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = ((yaw - (math.pi / 4.0)).abs() < 0.05) | torch.tensor(
        [name == dense and int(frame) == late for name, frame in zip(names, frames)]
    )
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten().tolist()
    yaw = yaw.to(device)
    base_color, base_freq, base_align, base_edge, base_spike, base_blue, base_link = _score(model, coarse, hint, field, hold_ids)
    print(
        f"留出 {len(hold_ids)}  颜色 {base_color:.4f}  高频 {base_freq:.4f}  "
        f"边缘对齐 {base_align:.3f}  边缘比 {base_edge:.3f}  新增边 {base_spike:.4f}  "
        f"底部蓝 {base_blue:.3f}  与生成相关 {base_link:.3f}",
        flush=True,
    )
    opt = torch.optim.AdamW(model.refiner.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    best = base_color
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 400
    for step in range(1, steps + 1):
        model.train()
        choice = train_ids[torch.randint(0, len(train_ids), (8,))].tolist()
        target = field[choice]
        sharp = _sharp(model, coarse[choice], hint[choice])
        color = (sharp - target).abs().mean()
        freq = (_highpass(sharp) - _highpass(target)).abs().mean()
        loss = color + freq
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 40 == 0 or step == steps:
            score, freq_hold, align, ratio, spike, blue, linked = _score(model, coarse, hint, field, hold_ids)
            print(
                f"清晰 {step}/{steps}  颜色 {float(color):.4f}  高频 {float(freq):.4f}  "
                f"留出 {score:.4f}  高频 {freq_hold:.4f}  边缘对齐 {align:.3f}  边缘比 {ratio:.3f}  "
                f"新增边 {spike:.4f}  底部蓝 {blue:.3f}  相关 {linked:.3f}",
                flush=True,
            )
            if score < best - 0.004 and spike < 0.01 and blue < 0.2:
                best = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 5 and step >= 80:
                print("留出高频不再下降，停止", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    final_color, final_freq, final_align, final_edge, final_spike, final_blue, final_link = _score(model, coarse, hint, field, hold_ids)
    print(
        f"采用颜色 {final_color:.4f}  原先 {base_color:.4f}  边缘比 {final_edge:.3f}  "
        f"新增边 {final_spike:.4f}  底部蓝 {final_blue:.3f}  相关 {final_link:.3f}",
        flush=True,
    )
    _strip(model, coarse, hint, field, yaw, names)
    gap = _gap(model, coarse, hint, field, yaw, names)
    print(f"前与左的画面差 {gap:.4f}", flush=True)
    if final_color > 0.06 or final_spike > 0.01 or final_blue > 0.2 or gap < 0.04:
        print("清晰度没有明显提高，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["scene_model"] = True
    source["clear_color"] = float(final_color)
    source["clear_freq"] = float(final_freq)
    torch.save(source, ROOT / "outputs" / "sbzrv_clear.pt")
    print(f"已保存 {ROOT / 'outputs' / 'sbzrv_clear.pt'}", flush=True)


def _hints(names, frames, yaw):
    import numpy as np
    from .forward_demo import RING, _nearest, _stamps
    from .rays import blend, rigs

    table = {}
    rig = rigs()
    hints = []
    fields = []
    for index, name in enumerate(names):
        if name not in table:
            table[name] = {camera: _stamps(name, camera) for camera in RING}
        stamp = table[name][RING[0]][int(frames[index])]
        photos = []
        for camera in RING:
            hit = _nearest(table[name][camera], stamp)
            path = ROOT / "data" / "av2" / name / "cameras" / camera / f"{hit}.jpg"
            photos.append(torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()))
        angle = float(yaw[index])
        view = blend(photos, angle, rig[name], pool=4).cpu()
        hints.append(view)
        fields.append(view)
        if index % 40 == 0:
            print(f"条件 {index + 1}/{len(names)}", flush=True)
    return torch.stack(hints), torch.stack(fields)


def _strip(model, coarse, hint, image, yaw, names):
    shots = []
    dense = names[0]
    with torch.no_grad():
        for want in (0.0, math.pi / 4, math.pi / 2, math.pi):
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05:
                    continue
                shots.append(_sharp(model, coarse[index:index + 1], hint[index:index + 1])[0].cpu())
                shots.append(image[index].cpu())
                break
    if not shots:
        return
    strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
    Image.fromarray((strip.clamp(0, 1).numpy() * 255).astype("uint8")).save(ROOT / "outputs" / "clear_fit.png")


def _gap(model, coarse, hint, image, yaw, names):
    dense = names[0]
    found = {}
    with torch.no_grad():
        for want, key in ((0.0, "front"), (math.pi / 2, "left")):
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05:
                    continue
                found[key] = _sharp(model, coarse[index:index + 1], hint[index:index + 1])[0]
                break
    if len(found) < 2:
        return 0.0
    return float((found["front"] - found["left"]).abs().mean())


if __name__ == "__main__":
    main()
