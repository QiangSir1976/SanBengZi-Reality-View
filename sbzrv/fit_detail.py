"""Teach the scene model the 16×16 grid it was pooling away.

The 8×8 path stays frozen, so the virtual camera and the yaw it already
learned do not move. A zero-start branch reads the unpooled grid and is
kept only when a held-out angle gets sharper without the views collapsing.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder, patch_tokens
from .fit_orbit import _photo
from .infer import sample


def _edge(image: torch.Tensor) -> torch.Tensor:
    gray = image.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean()
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean()
    return dx + dy


def _score(model, codec, mean, std, vision, image, yaw, pixels, view, shape):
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
                noise=noise, yaw=yaw[index:index + 1], pixels=pixels[index:index + 1, None],
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            goal = image[index:index + 1, None]
            color += float((picture - goal).abs().mean())
            made += float(_edge(picture))
            wanted += float(_edge(goal))
    count = max(vision.shape[0], 1)
    return color / count, made / max(wanted, 1e-6)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_detail.pt"
    if not source_path.is_file():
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
    pixels = patch_tokens(surround.reshape(-1, 3, 256, 256))
    pixels = pixels.reshape(surround.shape[0], -1, pixels.shape[-1])
    encoder = DinoV2Encoder().to(device).eval()
    with torch.no_grad():
        flat = surround.reshape(-1, 3, 256, 256)
        fine = []
        for start in range(0, flat.shape[0], 14):
            batch = flat[start:start + 14].to(device)
            fine.append(encoder.forward_images(batch, pooled=False).cpu())
        width = fine[0].shape[-1]
        fine = torch.cat(fine, 0).reshape(surround.shape[0], -1, width)
    del encoder, surround
    names = pack["log"]
    frames = pack["frame"]
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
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
    model.eval()
    for name, param in model.named_parameters():
        keep = (
            "cross_fine" in name
            or name.startswith("fine_")
            or name.startswith("final")
            or name.startswith("blocks.6")
            or name.startswith("blocks.7")
        )
        param.requires_grad_(keep)
    view = torch.zeros(4, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    row_of = {int(pack_index): row for row, pack_index in enumerate(train_ids.tolist())}
    groups = {}
    for pack_index, name in enumerate(names):
        if bool(hold[pack_index]):
            continue
        groups.setdefault((name, int(frames[pack_index])), []).append(row_of[pack_index])
    groups = [ids for ids in groups.values() if len(ids) >= 2]
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    pixel_params = [param for name, param in named if name.startswith("fine_pixels")]
    branch = [param for name, param in named if ("cross_fine" in name or name.startswith("fine_")) and not name.startswith("fine_pixels")]
    tail = [param for name, param in named if not name.startswith("fine_") and "cross_fine" not in name]
    opt = torch.optim.AdamW(
        [
            {"params": tail, "lr": 2e-5},
            {"params": branch, "lr": 2e-4},
            {"params": pixel_params, "lr": 1e-3},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    base_color, base_edge = _score(model, codec, mean, std, hold_v, hold_i, hold_y, hold_p, view[:1], shape)
    print(f"训练 {int(train_ids.shape[0])}  留出 {int(hold_ids.shape[0])}  颜色 {base_color:.4f}  边缘比 {base_edge:.3f}", flush=True)
    best = base_edge
    best_color = base_color
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 240
    for step in range(1, steps + 1):
        picked = []
        for group in (groups[int(slot)] for slot in torch.randint(0, len(groups), (2,))):
            order = torch.randperm(len(group))[:2]
            picked.extend(group[int(slot)] for slot in order)
        choice = torch.tensor(picked, dtype=torch.long, device=device)
        target = train_i[choice, None]
        tokens_b = train_v[choice, None]
        pixels_b = train_p[choice, None]
        yaw_b = train_y[choice]
        with torch.no_grad():
            latent = (codec.encode(target) - mean) / std
        epsilon = torch.randn_like(latent)
        ones = torch.ones(4, device=device)
        zeros = torch.zeros(4, device=device)
        velocity = model(epsilon, ones, zeros, tokens_b, view, yaw=yaw_b, pixels=pixels_b)
        pred = epsilon - velocity
        photo, color = _photo(codec, pred, target, std, mean)
        apart = (pred[0] - pred[1] - (latent[0] - latent[1])).pow(2).mean()
        apart = apart + (pred[2] - pred[3] - (latent[2] - latent[3])).pow(2).mean()
        loss = (pred - latent).abs().mean() + photo + apart
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pixel_params + branch + tail, 1.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score, ratio = _score(model, codec, mean, std, hold_v, hold_i, hold_y, hold_p, view[:1], shape)
            print(
                f"细节 {step}/{steps}  颜色 {float(color):.4f}  分开 {float(apart):.4f}  "
                f"留出 {score:.4f}  边缘比 {ratio:.3f}",
                flush=True,
            )
            if ratio > best + 0.02 and score < base_color + 0.008:
                best = ratio
                best_color = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 8 and step >= 120:
                print("留出边缘不再变清晰，停止", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    final_color, final_edge = _score(model, codec, mean, std, hold_v, hold_i, hold_y, hold_p, view[:1], shape)
    print(f"采用边缘比 {final_edge:.3f}  原先 {base_edge:.3f}  颜色 {final_color:.4f}", flush=True)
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
                    model, shape, fine[index:index + 1, None].to(device), view[:1],
                    noise=noise, yaw=yaw[index:index + 1].to(device),
                    pixels=pixels[index:index + 1, None].to(device),
                )
                picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0].cpu()
                shots.append(picture)
                shots.append(image[index])
                break
    gap = float((shots[0] - shots[2]).abs().mean()) if len(shots) >= 4 else 0.0
    print(f"前与左的画面差 {gap:.4f}", flush=True)
    if shots:
        strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
        Image.fromarray((strip.clamp(0, 1).numpy() * 255).astype("uint8")).save(ROOT / "outputs" / "detail_fit.png")
    if final_edge < base_edge + 0.04 or final_color > base_color + 0.008 or gap < 0.04:
        print("清晰度没有明显提高，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["vision_grid"] = 16
    dest = ROOT / "outputs" / "sbzrv_detail.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
