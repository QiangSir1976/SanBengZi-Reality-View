"""Sharpen the one-step orbit model.

The codec already reconstructs the orbit targets with their edges. The one-step
sample does not: a pixel loss is satisfied by a smooth average whenever the
fence or lane line is a few pixels off. This pass weights multi-scale edges
and the high-frequency part of the codec latent, and keeps the result only
when a held-out angle gets sharper without the views collapsing together.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder
from .infer import sample


def _edge(image: torch.Tensor) -> torch.Tensor:
    scene = image[..., :176, :]
    gray = scene.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean()
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean()
    return dx + dy


def _grads(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = image.reshape(-1, image.shape[-3], image.shape[-2], image.shape[-1])
    return flat[..., :, 1:] - flat[..., :, :-1], flat[..., 1:, :] - flat[..., :-1, :]


def _grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = pred.new_zeros(())
    weight = 1.0
    left, right = pred, target
    for _ in range(3):
        px, py = _grads(left)
        tx, ty = _grads(right)
        loss = loss + weight * ((px - tx).abs().mean() + (py - ty).abs().mean())
        weight *= 0.5
        left = F.avg_pool2d(left.reshape(-1, left.shape[-3], left.shape[-2], left.shape[-1]), 2)
        right = F.avg_pool2d(right.reshape(-1, right.shape[-3], right.shape[-2], right.shape[-1]), 2)
    return loss


def _high(latent: torch.Tensor) -> torch.Tensor:
    flat = latent.reshape(-1, latent.shape[-3], latent.shape[-2], latent.shape[-1])
    smooth = F.avg_pool2d(flat, kernel_size=5, stride=1, padding=2)
    return latent - smooth.reshape_as(latent)


def _score(model, codec, mean, std, vision, image, yaw, view, shape):
    model.eval()
    color = 0.0
    made = 0.0
    wanted = 0.0
    with torch.no_grad():
        for index in range(vision.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=vision.device)
            latent = sample(
                model, shape, vision[index:index + 1, None], view,
                noise=noise, yaw=yaw[index:index + 1],
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            goal = image[index:index + 1, None]
            color += float((picture - goal).abs().mean())
            made += float(_edge(picture))
            wanted += float(_edge(goal))
    model.train()
    model.time_slot = 3
    count = max(vision.shape[0], 1)
    return color / count, made / max(wanted, 1e-6)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_orbit.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    image = pack["image"].float()
    yaw = pack["yaw"].float()
    encoder = DinoV2Encoder().to(device).eval()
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
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()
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
    detail = [param for name, param in model.named_parameters() if name.startswith(("final", "blocks.6", "blocks.7", "yaw_"))]
    rest = [param for name, param in model.named_parameters() if not name.startswith(("final", "blocks.6", "blocks.7", "yaw_"))]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": 6e-6}, {"params": detail, "lr": 4e-5}],
        betas=(0.9, 0.95),
    )
    base_color, base_edge = _score(model, codec, mean, std, hold_v, hold_i, hold_y, view[:1], shape)
    print(f"留出颜色 {base_color:.4f}  边缘比 {base_edge:.3f}", flush=True)
    best = base_edge
    best_color = base_color
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 240
    for step in range(1, steps + 1):
        choice = torch.randint(0, train_v.shape[0], (4,), device=device)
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
        decoded = codec.decode(pred * std + mean)
        color = (decoded - target).abs().mean()
        edges = _grad_loss(decoded, target)
        fine = (_high(pred) - _high(latent)).abs().mean()
        body = (pred - latent).abs().mean()
        ramp = min(1.0, step / 30.0)
        loss = body + 0.35 * color + (3.0 + 9.0 * ramp) * edges + 2.0 * fine
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score, ratio = _score(model, codec, mean, std, hold_v, hold_i, hold_y, view[:1], shape)
            print(
                f"清晰 {step}/{steps}  颜色 {float(color):.4f}  边缘 {float(edges):.4f}  "
                f"留出 {score:.4f}  边缘比 {ratio:.3f}",
                flush=True,
            )
            if ratio > best + 0.01 and score < base_color + 0.02:
                best = ratio
                best_color = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 6 and step >= 80:
                print("留出边缘不再变清晰，停止", flush=True)
                break
    model.load_state_dict(best_state)
    final_color, final_edge = _score(model, codec, mean, std, hold_v, hold_i, hold_y, view[:1], shape)
    print(f"采用边缘比 {final_edge:.3f}  原先 {base_edge:.3f}  颜色 {final_color:.4f}", flush=True)
    model.eval()
    shots = []
    wants = (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
    with torch.no_grad():
        for want in wants:
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05:
                    continue
                torch.manual_seed(0)
                noise = torch.randn(shape, device=device)
                latent = sample(
                    model, shape, tokens[index:index + 1, None].to(device), view[:1],
                    noise=noise, yaw=yaw[index:index + 1].to(device),
                )
                picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0].cpu()
                shots.append(picture)
                shots.append(image[index])
                break
        if len(shots) >= 2:
            gap = float((shots[0] - shots[2]).abs().mean()) if len(shots) >= 4 else 1.0
        else:
            gap = 0.0
    print(f"前与左的画面差 {gap:.4f}", flush=True)
    if shots:
        strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
        Image.fromarray((strip.clamp(0, 1).numpy() * 255).astype("uint8")).save(ROOT / "outputs" / "sharp_fit.png")
    if final_edge < base_edge + 0.04 or gap < 0.04:
        print("清晰度没有明显提高，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    dest = ROOT / "outputs" / "sbzrv_sharp.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
