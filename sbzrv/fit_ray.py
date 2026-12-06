"""Teach the one-step generator where each ray looks.

Directions are added to the tokens. The picture is still one sample from noise,
then the decoder. Camera pixels are not copied onto the view.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder, patch_tokens
from .infer import sample
from .rays import align_rays, rigs


def _p99(image: torch.Tensor) -> torch.Tensor:
    gray = image.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs()
    return torch.quantile(dx.flatten(), 0.99)


def _spike(pred: torch.Tensor, goal: torch.Tensor) -> float:
    gray_p = pred.float().mean(dim=-3, keepdim=True)
    gray_g = goal.float().mean(dim=-3, keepdim=True)
    made = (gray_p[..., :, 1:] - gray_p[..., :, :-1]).abs()
    want = (gray_g[..., :, 1:] - gray_g[..., :, :-1]).abs()
    level = torch.quantile(want.flatten(), 0.99)
    fresh = (made > level) & (want < level * 0.25)
    return float(fresh.float().mean())


def _grads(image: torch.Tensor):
    flat = image.reshape(-1, image.shape[-3], image.shape[-2], image.shape[-1])
    return flat[..., :, 1:] - flat[..., :, :-1], flat[..., 1:, :] - flat[..., :-1, :]


def _score(model, codec, mean, std, vision, pixels, image, yaw, queries, keys, photos, view, shape):
    model.eval()
    color = 0.0
    made = 0.0
    wanted = 0.0
    spike = 0.0
    ground = 0.0
    with torch.no_grad():
        for index in range(vision.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=vision.device)
            latent = sample(
                model, shape, vision[index:index + 1, None], view,
                noise=noise, yaw=yaw[index:index + 1], pixels=pixels[index:index + 1, None],
                query_rays=queries[index:index + 1], key_rays=keys[index:index + 1],
                photos=photos[index:index + 1],
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            goal = image[index:index + 1, None]
            color += float((picture - goal).abs().mean())
            made += float(_p99(picture))
            wanted += float(_p99(goal))
            spike += _spike(picture, goal)
            ground += _bottom(picture, goal)
    model.train()
    model.time_slot = 3
    count = max(vision.shape[0], 1)
    return color / count, made / max(wanted, 1e-6), spike / count, ground / count


def _bottom(pred: torch.Tensor, goal: torch.Tensor) -> float:
    return float((pred[..., -48:, :].mean(dim=(-2, -1)) - goal[..., -48:, :].mean(dim=(-2, -1))).abs().mean())


def _group(name: str) -> str | None:
    if name.startswith("ray_gather"):
        return "ray"
    if name.startswith("final"):
        return "final"
    return None


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_form.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    rates = {"ray": 1e-3, "final": 3e-5}
    buckets = {key: [] for key in rates}
    for name, param in model.named_parameters():
        group = _group(name)
        param.requires_grad_(group is not None)
        if group is not None:
            buckets[group].append(param)
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    image = pack["image"].float()
    yaw = pack["yaw"].float()
    names = pack["log"]
    frames = pack["frame"]
    table = rigs()
    queries = []
    keys = []
    for index, name in enumerate(names):
        rig = {key: value.to(device) if torch.is_tensor(value) else value for key, value in table[name].items()}
        query, key = align_rays(float(yaw[index]), 0.0, rig, patch=64)
        queries.append(query[0].cpu())
        keys.append(key[0].cpu())
    queries = torch.stack(queries)
    keys = torch.stack(keys)
    encoder = DinoV2Encoder().to(device).eval()
    flat = surround.reshape(-1, 3, 256, 256)
    with torch.no_grad():
        pieces = []
        for start in range(0, flat.shape[0], 14):
            pieces.append(encoder.forward_images(flat[start:start + 14].to(device), pooled=False).cpu())
        tokens = torch.cat(pieces, 0)
    del encoder
    count = surround.shape[0]
    tokens = tokens.reshape(count, -1, tokens.shape[-1])
    pixels = patch_tokens(flat).reshape(count, -1, 768)
    photos = surround
    del flat
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()
    print(f"训练 {int(train_ids.shape[0])}  留出 {int(hold_ids.shape[0])}", flush=True)

    def take(ids):
        return tokens[ids], pixels[ids], image[ids], yaw[ids], queries[ids], keys[ids], photos[ids]

    train_v, train_p, train_i, train_y, train_q, train_k, train_f = take(train_ids)
    hold_v, hold_p, hold_i, hold_y, hold_q, hold_k, hold_f = take(hold_ids)
    hold_v, hold_p, hold_i = hold_v.to(device), hold_p.to(device), hold_i.to(device)
    hold_y, hold_q, hold_k, hold_f = hold_y.to(device), hold_q.to(device), hold_k.to(device), hold_f.to(device)
    model.time_slot = 3
    model.use_rays = True
    model.train()
    view = torch.zeros(1, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    opt = torch.optim.AdamW(
        [{"params": buckets[name], "lr": rate} for name, rate in rates.items() if buckets[name]],
        betas=(0.9, 0.95), weight_decay=0.0,
    )
    base_color, base_edge, base_spike, base_ground = _score(
        model, codec, mean, std, hold_v, hold_p, hold_i, hold_y, hold_q, hold_k, hold_f, view[:1], shape,
    )
    print(
        f"留出颜色 {base_color:.4f}  强边缘 {base_edge:.3f}  新边 {base_spike:.4f}  近处 {base_ground:.4f}",
        flush=True,
    )
    best = base_edge
    best_color = base_color
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 240
    for step in range(1, steps + 1):
        choice = torch.randint(0, train_v.shape[0], (1,))
        target = train_i[choice, None].to(device)
        epsilon = torch.randn(1, 1, model.latent_channels, model.latent_size, model.latent_size, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            velocity = model(
                epsilon, torch.ones(1, device=device), torch.zeros(1, device=device),
                train_v[choice, None].to(device), view, yaw=train_y[choice].to(device),
                pixels=train_p[choice, None].to(device),
                query_rays=train_q[choice].to(device), key_rays=train_k[choice].to(device),
                photos=train_f[choice].to(device),
            )
            pred = epsilon - velocity
            decoded = codec.decode(pred.float() * std + mean)
        color = (decoded - target).abs().mean()
        px, py = _grads(decoded)
        tx, ty = _grads(target)
        wx = tx.abs() / tx.abs().mean().clamp_min(1e-4)
        wy = ty.abs() / ty.abs().mean().clamp_min(1e-4)
        edges = ((px - tx).abs() * wx).mean() + ((py - ty).abs() * wy).mean()
        loss = color + 8.0 * edges
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([param for param in model.parameters() if param.requires_grad], 1.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score, ratio, spike, ground = _score(
                model, codec, mean, std, hold_v, hold_p, hold_i, hold_y, hold_q, hold_k, hold_f, view[:1], shape,
            )
            print(
                f"射线 {step}/{steps}  颜色 {float(color):.4f}  边缘 {float(edges):.4f}  "
                f"留出 {score:.4f}  强边缘 {ratio:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
                flush=True,
            )
            if ratio > best + 0.05 and score <= base_color + 0.015 and spike < 0.015 and ground < base_ground:
                best = ratio
                best_color = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 5 and step >= 100:
                print("留出强边缘不再上升，停止", flush=True)
                break
    model.eval()
    shots = []
    wants = (0.0, math.pi / 2, math.pi, math.pi / 4)
    with torch.no_grad():
        for want in wants:
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05 or int(frames[index]) == late:
                    continue
                torch.manual_seed(0)
                noise = torch.randn(shape, device=device)
                latent = sample(
                    model, shape, tokens[index:index + 1, None].to(device), view[:1],
                    noise=noise, yaw=yaw[index:index + 1].to(device),
                    pixels=pixels[index:index + 1, None].to(device),
                    query_rays=queries[index:index + 1].to(device),
                    key_rays=keys[index:index + 1].to(device),
                    photos=photos[index:index + 1].to(device),
                )
                shots.append(codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0].cpu())
                shots.append(image[index])
                break
    if shots:
        strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
        Image.fromarray((strip.clamp(0, 1).numpy() * 255).astype("uint8")).save(ROOT / "outputs" / "ray_fit.png")
        print("对照图 outputs/ray_fit.png", flush=True)
    model.load_state_dict(best_state)
    final_color, final_edge, final_spike, final_ground = _score(
        model, codec, mean, std, hold_v, hold_p, hold_i, hold_y, hold_q, hold_k, hold_f, view[:1], shape,
    )
    print(
        f"采用强边缘 {final_edge:.3f}  原先 {base_edge:.3f}  颜色 {final_color:.4f}  "
        f"新边 {final_spike:.4f}  近处 {final_ground:.4f}",
        flush=True,
    )
    if final_edge < 0.45 or final_color > base_color + 0.015 or final_spike >= 0.015 or final_ground >= base_ground:
        print("生成画面还不够清晰，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["ray_ready"] = True
    source["ray_edge"] = final_edge
    source["scene_model"] = True
    dest = ROOT / "outputs" / "sbzrv_ray.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
