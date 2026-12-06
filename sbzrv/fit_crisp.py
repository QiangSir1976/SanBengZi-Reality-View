"""Restore the mid frequencies the one-step scene sample dropped.

The head reads the generated latent and the encoded camera tokens. It never
sees a camera image, and a held-out angle keeps the weights only when the
8-pixel structure gets closer to the target without new seams.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder, patch_tokens
from .infer import sample


def _flat(image: torch.Tensor) -> torch.Tensor:
    return image.reshape(-1, image.shape[-3], image.shape[-2], image.shape[-1])


def _cells(image: torch.Tensor, size: int = 16):
    flat = _flat(image)
    count, channels, height, width = flat.shape
    flat = flat.reshape(count, channels, height // size, size, width // size, size)
    center = flat.mean(dim=(3, 5))
    spread = flat.var(dim=(3, 5), unbiased=False).sqrt()
    return center, spread


def _p99(image: torch.Tensor) -> float:
    gray = image.float().mean(dim=-3)
    jump = (gray[..., :, 1:] - gray[..., :, :-1]).abs().flatten()
    return float(torch.quantile(jump, 0.99))


def _fill_sky(image: torch.Tensor) -> torch.Tensor:
    """The orbit teacher paints missed rays with sky. The lower misses become road color."""
    filled = image.clone()
    for index in range(filled.shape[0]):
        photo = filled[index]
        sky = photo[:, :32].reshape(3, -1).median(dim=1).values
        delta = (photo - sky[:, None, None]).abs().mean(dim=0)
        height = photo.shape[-2]
        rows = torch.arange(height, device=photo.device)[:, None]
        miss = (delta < 0.045) & (rows > int(height * 0.42))
        if int(miss.sum()) < 32:
            continue
        road = photo[:, int(height * 0.34):int(height * 0.50)].reshape(3, -1).median(dim=1).values
        photo[:, miss] = road[:, None]
    return filled


def _mid(image: torch.Tensor) -> torch.Tensor:
    flat = _flat(image)
    height, width = flat.shape[-2:]
    fine = F.interpolate(F.avg_pool2d(flat, 8), size=(height, width), mode="bilinear", align_corners=False)
    coarse = F.interpolate(F.avg_pool2d(flat, 16), size=(height, width), mode="bilinear", align_corners=False)
    return fine - coarse


def _edge(image: torch.Tensor) -> float:
    gray = image.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean()
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean()
    return float(dx + dy)


def _spike(picture: torch.Tensor, coarse: torch.Tensor) -> float:
    made = picture.float().mean(dim=-3)
    base = coarse.float().mean(dim=-3)
    extra = (made[..., :, 1:] - made[..., :, :-1]).abs() - (base[..., :, 1:] - base[..., :, :-1]).abs()
    return float((extra > 0.25).float().mean())


def _paint(model, latent, std, mean, codec):
    latent = latent.float() + model.crisp(latent.float())
    return codec.decode(latent * std + mean).clamp(0, 1)


def _score(model, codec, mean, std, vision, image, yaw, pixels, view, shape):
    model.eval()
    layout = 0.0
    mid_error = 0.0
    made = 0.0
    wanted = 0.0
    edge_made = 0.0
    edge_wanted = 0.0
    spike = 0.0
    tail_made = 0.0
    tail_wanted = 0.0
    with torch.no_grad():
        for index in range(vision.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=vision.device)
            latent = sample(
                model, shape, vision[index:index + 1, None], view,
                noise=noise, yaw=yaw[index:index + 1], pixels=pixels[index:index + 1, None],
            )
            coarse = codec.decode(latent.float() * std + mean).clamp(0, 1)
            picture = _paint(model, latent, std, mean, codec)
            goal = image[index:index + 1, None]
            layout += float((F.avg_pool2d(_flat(picture), 16) - F.avg_pool2d(_flat(goal), 16)).abs().mean())
            mid_error += float((_mid(picture) - _mid(goal)).abs().mean())
            made += float(_mid(picture).abs().mean())
            wanted += float(_mid(goal).abs().mean())
            edge_made += _edge(picture)
            edge_wanted += _edge(goal)
            spike += _spike(picture, coarse)
            if index < 8:
                tail_made += _p99(picture)
                tail_wanted += _p99(goal)
    count = max(vision.shape[0], 1)
    return {
        "layout": layout / count,
        "mid": mid_error / count,
        "band": made / max(wanted, 1e-6),
        "edge": edge_made / max(edge_wanted, 1e-6),
        "spike": spike / count,
        "p99": tail_made / max(tail_wanted, 1e-6),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_crisp.pt"
    if not source_path.is_file():
        source_path = ROOT / "outputs" / "sbzrv_detail.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    image = pack["image"].float()
    if float(image.max()) > 1.5:
        image = image / 255.0
    image = _fill_sky(image)
    print(f"路底已换成路面颜色", flush=True)
    yaw = pack["yaw"].float()
    pixels = patch_tokens(surround.reshape(-1, 3, 256, 256))
    pixels = pixels.reshape(surround.shape[0], -1, pixels.shape[-1])
    encoder = DinoV2Encoder().to(device).eval()
    with torch.no_grad():
        flat = surround.reshape(-1, 3, 256, 256)
        fine = []
        for start in range(0, flat.shape[0], 14):
            fine.append(encoder.forward_images(flat[start:start + 14].to(device), pooled=False).cpu())
            if start % 280 == 0:
                print(f"编码 {start + 14}/{flat.shape[0]}", flush=True)
        width = fine[0].shape[-1]
        fine = torch.cat(fine, 0).reshape(surround.shape[0], -1, width)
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
    train_v = fine[train_ids].to(device)
    train_i = image[train_ids].to(device)
    train_y = yaw[train_ids].to(device)
    train_p = pixels[train_ids].to(device)
    hold_v = fine[hold_ids].to(device)
    hold_i = image[hold_ids].to(device)
    hold_y = yaw[hold_ids].to(device)
    hold_p = pixels[hold_ids].to(device)
    model.time_slot = 3
    for param in model.parameters():
        param.requires_grad_(False)
    trained = []
    for name, param in model.named_parameters():
        if name.startswith(("crisp", "fine_pixels", "blocks.6", "blocks.7", "final")):
            param.requires_grad_(True)
            trained.append(param)
    view = torch.zeros(2, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    opt = torch.optim.AdamW(
        [
            {"params": list(model.crisp.parameters()), "lr": 3e-4},
            {"params": list(model.fine_pixels.parameters()), "lr": 2e-4},
            {"params": [param for name, param in model.named_parameters() if name.startswith(("blocks.6", "blocks.7", "final"))], "lr": 1e-5},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    base = _score(model, codec, mean, std, hold_v, hold_i, hold_y, hold_p, view[:1], shape)
    print(
        f"留出 {len(hold_ids)}  布局 {base['layout']:.4f}  强边比 {base['p99']:.3f}  "
        f"边缘比 {base['edge']:.3f}  新增边 {base['spike']:.4f}",
        flush=True,
    )
    best_tail = base["p99"]
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 120
    for step in range(1, steps + 1):
        model.train()
        choice = torch.randint(0, train_v.shape[0], (2,), device=device)
        target = train_i[choice, None]
        tokens_b = train_v[choice, None]
        pixels_b = train_p[choice, None]
        yaw_b = train_y[choice]
        epsilon = torch.randn(
            target.shape[0], 1, model.latent_channels, model.latent_size, model.latent_size, device=device,
        )
        ones = torch.ones(target.shape[0], device=device)
        zeros = torch.zeros(target.shape[0], device=device)
        velocity = model(epsilon, ones, zeros, tokens_b, view, yaw=yaw_b, pixels=pixels_b)
        picture = _paint(model, epsilon - velocity, std, mean, codec)
        center, spread = _cells(picture)
        goal_center, goal_spread = _cells(target)
        loss = (center - goal_center).abs().mean() + (spread - goal_spread).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        opt.step()
        if step == 1 or step % 40 == 0 or step == steps:
            score = _score(model, codec, mean, std, hold_v, hold_i, hold_y, hold_p, view[:1], shape)
            print(
                f"清晰 {step}/{steps}  布局 {score['layout']:.4f}  强边比 {score['p99']:.3f}  "
                f"边缘比 {score['edge']:.3f}  新增边 {score['spike']:.4f}",
                flush=True,
            )
            better = (
                score["p99"] > best_tail + 0.04
                and score["layout"] <= base["layout"] + 0.004
                and score["spike"] < 0.012
                and score["p99"] < 0.85
            )
            if better:
                best_tail = score["p99"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 3 and step >= 80:
                print("强边没有继续变清楚，停止", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    final = _score(model, codec, mean, std, hold_v, hold_i, hold_y, hold_p, view[:1], shape)
    print(
        f"采用强边比 {final['p99']:.3f}  原先 {base['p99']:.3f}  布局 {final['layout']:.4f}  "
        f"新增边 {final['spike']:.4f}",
        flush=True,
    )
    _strip(model, codec, mean, std, fine, image, yaw, pixels, names, shape, device)
    kept = (
        final["p99"] > base["p99"] + 0.04
        and final["layout"] <= base["layout"] + 0.004
        and final["spike"] < 0.012
        and final["p99"] < 0.85
    )
    if not kept:
        print("强边没有明显变清楚，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["scene_model"] = True
    source["crisp_edge"] = float(final["edge"])
    torch.save(source, ROOT / "outputs" / "sbzrv_crisp.pt")
    print(f"已保存 {ROOT / 'outputs' / 'sbzrv_crisp.pt'}", flush=True)


def _strip(model, codec, mean, std, fine, image, yaw, pixels, names, shape, device):
    shots = []
    dense = names[0]
    view = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        for want in (0.0, math.pi / 4, math.pi / 2, math.pi):
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05:
                    continue
                torch.manual_seed(0)
                noise = torch.randn(shape, device=device)
                latent = sample(
                    model, shape, fine[index:index + 1, None].to(device), view,
                    noise=noise, yaw=yaw[index:index + 1].to(device),
                    pixels=pixels[index:index + 1, None].to(device),
                )
                shots.append(_paint(model, latent, std, mean, codec)[0, 0].cpu())
                shots.append(image[index].cpu())
                break
    if len(shots) < 2:
        return
    sheet = torch.cat(shots, dim=2)
    array = (sheet.permute(1, 2, 0).numpy() * 255).astype("uint8")
    Image.fromarray(array).save(ROOT / "outputs" / "crisp_fit.png")


if __name__ == "__main__":
    main()
