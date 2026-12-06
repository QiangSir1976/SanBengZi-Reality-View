"""Train the camera-paint stage that restores edges on the one-step sample.

The sample stays the layout. The stage learns which of the seven photos
paints each area. A held-out angle has to get sharper, and the forward view
has to stay different from the left view.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder
from .infer import sample
from .sharpen import CameraPaint


def _edge(image: torch.Tensor) -> torch.Tensor:
    scene = image[..., :176, :]
    gray = scene.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean()
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean()
    return dx + dy


def _score(painter, soft, photos, yaw, target):
    painter.eval()
    color = 0.0
    made = 0.0
    wanted = 0.0
    with torch.no_grad():
        for start in range(0, soft.shape[0], 4):
            end = min(start + 4, soft.shape[0])
            picture = painter(soft[start:end], photos[start:end], yaw[start:end]).clamp(0, 1)
            goal = target[start:end]
            color += float((picture - goal).abs().mean()) * (end - start)
            made += float(_edge(picture)) * (end - start)
            wanted += float(_edge(goal)) * (end - start)
    painter.train()
    count = max(soft.shape[0], 1)
    return color / count, made / max(wanted, 1e-6)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    codec, model, mean, std = _runtime(ROOT / "outputs" / "sbzrv_orbit.pt", device)
    model.time_slot = 3
    model.eval()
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
    del encoder
    names = pack["log"]
    frames = pack["frame"]
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    view = torch.zeros(1, dtype=torch.long, device=device)
    torch.manual_seed(0)
    noise = torch.randn(shape, device=device)
    soft = []
    with torch.no_grad():
        for index in range(tokens.shape[0]):
            latent = sample(
                model, shape, tokens[index:index + 1, None].to(device), view,
                noise=noise, yaw=yaw[index:index + 1].to(device),
            )
            soft.append(codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0].cpu())
            if index == 0 or (index + 1) % 40 == 0 or index + 1 == tokens.shape[0]:
                print(f"采样 {index + 1}/{tokens.shape[0]}", flush=True)
    soft = torch.stack(soft)
    del codec, model, mean, std, tokens
    torch.cuda.empty_cache()
    train_s = soft[train_ids].to(device)
    train_p = surround[train_ids].to(device)
    train_y = yaw[train_ids].to(device)
    train_i = image[train_ids].to(device)
    hold_s = soft[hold_ids].to(device)
    hold_p = surround[hold_ids].to(device)
    hold_y = yaw[hold_ids].to(device)
    hold_i = image[hold_ids].to(device)
    row_of = {int(pack_index): row for row, pack_index in enumerate(train_ids.tolist())}
    groups = {}
    for pack_index, name in enumerate(names):
        if bool(hold[pack_index]):
            continue
        groups.setdefault((name, int(frames[pack_index])), []).append(row_of[pack_index])
    groups = [ids for ids in groups.values() if len(ids) >= 2]
    painter = CameraPaint().to(device)
    opt = torch.optim.AdamW(painter.parameters(), lr=1e-3, betas=(0.9, 0.95))
    base_color, base_edge = _score(painter, hold_s, hold_p, hold_y, hold_i)
    print(f"补边前 颜色 {base_color:.4f}  边缘比 {base_edge:.3f}", flush=True)
    best_mark = base_edge - base_color
    best_state = {key: value.detach().cpu().clone() for key, value in painter.state_dict().items()}
    steps = 1600
    for step in range(1, steps + 1):
        picked = []
        for group in (groups[int(slot)] for slot in torch.randint(0, len(groups), (4,))):
            order = torch.randperm(len(group))[:2]
            picked.extend(group[int(slot)] for slot in order)
        choice = torch.tensor(picked, dtype=torch.long, device=device)
        picture = painter(train_s[choice], train_p[choice], train_y[choice])
        target = train_i[choice]
        color = (picture - target).abs().mean()
        apart = (picture[0::2] - picture[1::2] - (target[0::2] - target[1::2])).abs().mean()
        weight = painter.last_weight
        peak = -(weight * weight.clamp_min(1e-6).log()).sum(dim=1).mean()
        loss = color + apart + 0.01 * peak
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(painter.parameters(), 2.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score, ratio = _score(painter, hold_s, hold_p, hold_y, hold_i)
            print(
                f"清晰 {step}/{steps}  颜色 {float(color):.4f}  留出 {score:.4f}  边缘比 {ratio:.3f}",
                flush=True,
            )
            mark = ratio - score
            if mark > best_mark:
                best_mark = mark
                best_state = {key: value.detach().cpu().clone() for key, value in painter.state_dict().items()}
    painter.load_state_dict(best_state)
    final_color, final_edge = _score(painter, hold_s, hold_p, hold_y, hold_i)
    print(f"采用边缘比 {final_edge:.3f}  原先 {base_edge:.3f}  颜色 {final_color:.4f}", flush=True)
    painter.eval()
    shots = []
    with torch.no_grad():
        for want in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
            for index, name in enumerate(names):
                if name != dense or abs(float(yaw[index]) - want) > 0.05:
                    continue
                picture = painter(
                    soft[index:index + 1].to(device),
                    surround[index:index + 1].to(device),
                    yaw[index:index + 1].to(device),
                ).clamp(0, 1)[0].cpu()
                shots.extend((soft[index], picture, image[index]))
                break
    gap = float((shots[1] - shots[4]).abs().mean()) if len(shots) >= 6 else 0.0
    print(f"前与左的画面差 {gap:.4f}", flush=True)
    if shots:
        strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
        Image.fromarray((strip.clamp(0, 1).numpy() * 255).astype("uint8")).save(ROOT / "outputs" / "edge_fit.png")
    if final_edge < 0.50 or gap < 0.04:
        print("清晰度没有明显提高，不保存", flush=True)
        return
    dest = ROOT / "outputs" / "sbzrv_paint.pt"
    torch.save({key: value.detach().cpu() for key, value in painter.state_dict().items()}, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
