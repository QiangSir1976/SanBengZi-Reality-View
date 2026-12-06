"""Teach the one-step scene model to follow yaw around the car.

Targets are multi-camera orbit views. The yaw branch starts at zero, so the
saved forward view is unchanged until these steps move it. A 45-degree ring
is held out to check that the view turns between the trained angles.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder
from .infer import sample
from .train import _highpass


def _photo(codec, pred, target, std, mean):
    decoded = codec.decode(pred * std + mean)
    color = (decoded - target).abs().mean()
    residual = (_highpass(decoded) - _highpass(target)).abs()
    sharp = residual.mean()
    strength = _highpass(target).detach().abs().mean(dim=-3, keepdim=True)
    weight = strength / strength.mean().clamp_min(1e-4)
    detail = (residual * weight).mean()
    return color + 2.0 * sharp + 4.0 * detail, color.detach()


def _error(model, codec, mean, std, vision, image, yaw, view, shape):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for index in range(vision.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=vision.device)
            latent = sample(
                model, shape, vision[index:index + 1, None], view,
                noise=noise, yaw=yaw[index:index + 1],
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            total += float((picture - image[index:index + 1, None]).abs().mean())
    model.train()
    model.time_slot = 3
    return total / max(vision.shape[0], 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = torch.load(ROOT / "outputs" / "sbzrv.pt", map_location="cpu", weights_only=False)
    from .cockpit import _runtime

    codec, model, mean, std = _runtime(ROOT / "outputs" / "sbzrv.pt", device)
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    image = pack["image"].float()
    yaw = pack["yaw"].float()
    encoder = DinoV2Encoder().to(device).eval()
    seen = []
    with torch.no_grad():
        flat = surround.reshape(-1, 3, 256, 256)
        tokens = []
        for start in range(0, flat.shape[0], 14):
            tokens.append(encoder.forward_images(flat[start:start + 14].to(device)).cpu())
        tokens = torch.cat(tokens, 0).reshape(surround.shape[0], -1, tokens[0].shape[-1])
    del encoder, surround
    names = pack["log"]
    frames = pack["frame"]
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor(
        [name == dense and int(frame) == late for name, frame in zip(names, frames)]
    )
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()
    print(f"训练 {int(train_ids.shape[0])}  留出45° {int(hold_ids.shape[0])}", flush=True)
    train_v = tokens[train_ids].to(device)
    train_i = image[train_ids].to(device)
    train_y = yaw[train_ids].to(device)
    hold_v = tokens[hold_ids].to(device)
    hold_i = image[hold_ids].to(device)
    hold_y = yaw[hold_ids].to(device)
    model.time_slot = 3
    model.train()
    view = torch.zeros(4, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    row_of = {int(pack_index): row for row, pack_index in enumerate(train_ids.tolist())}
    groups = {}
    for pack_index, name in enumerate(names):
        if bool(hold[pack_index]):
            continue
        groups.setdefault((name, int(frames[pack_index])), []).append(row_of[pack_index])
    groups = [ids for ids in groups.values() if len(ids) >= 2]
    yaw_params = [param for name, param in model.named_parameters() if name.startswith("yaw_")]
    rest = [param for name, param in model.named_parameters() if not name.startswith("yaw_")]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": 1e-5}, {"params": yaw_params, "lr": 2e-3}],
        betas=(0.9, 0.95),
    )
    baseline = _error(model, codec, mean, std, hold_v, hold_i, hold_y, view[:1], shape)
    print(f"留出 {baseline:.4f}", flush=True)
    best = baseline
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 400
    for step in range(1, steps + 1):
        picked = []
        for group in (groups[int(slot)] for slot in torch.randint(0, len(groups), (2,))):
            order = torch.randperm(len(group))[:2]
            picked.extend(group[int(slot)] for slot in order)
        choice = torch.tensor(picked, dtype=torch.long, device=device)
        target = train_i[choice, None]
        tokens_b = train_v[choice, None]
        yaw_b = train_y[choice]
        with torch.no_grad():
            latent = (codec.encode(target) - mean) / std
        epsilon = torch.randn_like(latent)
        ones = torch.ones(4, device=device)
        zeros = torch.zeros(4, device=device)
        velocity = model(epsilon, ones, zeros, tokens_b, view, yaw=yaw_b)
        pred = epsilon - velocity
        photo, color = _photo(codec, pred, target, std, mean)
        jump = (pred - latent).flatten(1).pow(2).mean()
        apart = (pred[0] - pred[1] - (latent[0] - latent[1])).pow(2).mean()
        apart = apart + (pred[2] - pred[3] - (latent[2] - latent[3])).pow(2).mean()
        loss = jump + photo + apart
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score = _error(model, codec, mean, std, hold_v, hold_i, hold_y, view[:1], shape)
            print(
                f"环绕 {step}/{steps}  像素 {float(color):.4f}  分开 {float(apart):.4f}  留出 {score:.4f}",
                flush=True,
            )
            if score + 0.0005 < best:
                best = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 6 and step >= 160:
                print("留出误差不再下降，停止", flush=True)
                break
    model.load_state_dict(best_state)
    final = _error(model, codec, mean, std, hold_v, hold_i, hold_y, view[:1], shape)
    print(f"采用留出 {final:.4f}  原先 {baseline:.4f}", flush=True)
    model.eval()
    shots = []
    wants = ((0.0, False), (math.pi / 2, False), (math.pi, False), (3 * math.pi / 2, False), (0.0, True))
    with torch.no_grad():
        for want_yaw, want_late in wants:
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want_yaw) > 0.05:
                    continue
                if (int(frames[index]) == late) != want_late:
                    continue
                torch.manual_seed(0)
                noise = torch.randn(shape, device=device)
                latent = sample(
                    model, shape, tokens[index:index + 1, None].to(device), view[:1],
                    noise=noise, yaw=yaw[index:index + 1].to(device),
                )
                picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0]
                shots.append(picture.cpu())
                shots.append(image[index])
                break
    if shots:
        strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
        out = (strip.clamp(0, 1).numpy() * 255).astype("uint8")
        Image.fromarray(out).save(ROOT / "outputs" / "orbit_fit.png")
        print("对照图 outputs/orbit_fit.png", flush=True)
    if final + 0.005 >= baseline:
        print("留出没有明显变好，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    dest = ROOT / "outputs" / "sbzrv_orbit.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
