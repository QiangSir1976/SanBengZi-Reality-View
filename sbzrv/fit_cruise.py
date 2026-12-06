"""Train the short-interval start used on the live view.

Same yaw: the previous clean latent is mixed with a little noise, and the
target is the current view. A yaw change mixes in much more noise for that
one step. The first frame of a chain still starts from pure noise. Encoder
features stay a condition. Noise levels are this prototype's design values.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder
from .fit_orbit import _photo
from .infer import CRUISE_NOISE, SWITCH_NOISE, sample


def _edge(image: torch.Tensor) -> float:
    gray = image.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs().mean()
    dy = (gray[..., 1:, :] - gray[..., :-1, :]).abs().mean()
    return float(dx + dy)


def _yaw_key(value: float) -> int:
    return int(round(math.degrees(float(value)) / 45.0)) % 8


def _chains(names, frames, yaw):
    groups = {}
    for index, name in enumerate(names):
        groups.setdefault((name, _yaw_key(yaw[index])), []).append(index)
    chains = []
    for ids in groups.values():
        ids = sorted(ids, key=lambda item: int(frames[item]))
        if len(ids) >= 2:
            chains.append(ids)
    return chains


def _same_frame(names, frames, yaw):
    groups = {}
    for index, name in enumerate(names):
        groups.setdefault((name, int(frames[index])), []).append(index)
    return [ids for ids in groups.values() if len({_yaw_key(yaw[item]) for item in ids}) >= 2]


def _step(model, latent_prev, vision, yaw, view, level, shape):
    return sample(
        model, shape, vision, view,
        z_prev=None if level >= 1 else latent_prev,
        noise_level=level, yaw=yaw,
    )


def _follow(model, codec, mean, std, tokens, latents, yaw, chain, view):
    color = 0.0
    made = 0.0
    wanted = 0.0
    carried = None
    counted = 0
    with torch.no_grad():
        for index in chain:
            level = 1.0 if carried is None else CRUISE_NOISE
            pred = _step(
                model, carried, tokens[index:index + 1, None], yaw[index:index + 1], view, level,
                latents[index:index + 1].shape,
            )
            picture = codec.decode(pred.float() * std + mean).clamp(0, 1)
            goal = codec.decode(latents[index:index + 1] * std + mean).clamp(0, 1)
            if carried is not None:
                color += float((picture - goal).abs().mean())
                made += _edge(picture)
                wanted += _edge(goal)
                counted += 1
            carried = pred.detach()
    if counted == 0:
        return 1.0, 0.0
    return color / counted, made / max(wanted, 1e-6)


def _once(model, codec, mean, std, tokens, latents, yaw, chain, view):
    color = 0.0
    made = 0.0
    wanted = 0.0
    with torch.no_grad():
        for index in chain[1:]:
            pred = sample(
                model, latents[index:index + 1].shape, tokens[index:index + 1, None], view,
                noise=torch.randn_like(latents[index:index + 1]), yaw=yaw[index:index + 1],
            )
            picture = codec.decode(pred.float() * std + mean).clamp(0, 1)
            goal = codec.decode(latents[index:index + 1] * std + mean).clamp(0, 1)
            color += float((picture - goal).abs().mean())
            made += _edge(picture)
            wanted += _edge(goal)
    count = max(len(chain) - 1, 1)
    return color / count, made / max(wanted, 1e-6)


def _open_color(model, codec, mean, std, tokens, latents, yaw, indices, view):
    total = 0.0
    with torch.no_grad():
        for index in indices:
            torch.manual_seed(0)
            pred = sample(
                model, latents[index:index + 1].shape, tokens[index:index + 1, None], view,
                noise=torch.randn_like(latents[index:index + 1]), yaw=yaw[index:index + 1],
            )
            picture = codec.decode(pred.float() * std + mean).clamp(0, 1)
            goal = codec.decode(latents[index:index + 1] * std + mean).clamp(0, 1)
            total += float((picture - goal).abs().mean())
    return total / max(len(indices), 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_detail.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    for param in codec.parameters():
        param.requires_grad_(False)
    for param in model.fine_pixels.parameters():
        param.requires_grad_(False)
    codec.eval()
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    surround = pack["surround"].float()
    image = pack["image"].float()
    yaw = pack["yaw"].float()
    names = pack["log"]
    frames = pack["frame"]
    encoder = DinoV2Encoder().to(device).eval()
    with torch.no_grad():
        flat = surround.reshape(-1, 3, 256, 256)
        tokens = []
        latents = []
        for start in range(0, flat.shape[0], 14):
            batch = flat[start:start + 14].to(device)
            tokens.append(encoder.forward_images(batch, pooled=False).cpu())
        tokens = torch.cat(tokens, 0)
        tokens = tokens.reshape(surround.shape[0], -1, tokens.shape[-1])
        for start in range(0, image.shape[0], 16):
            target = image[start:start + 16, None].to(device)
            latents.append(((codec.encode(target) - mean) / std).cpu())
        latents = torch.cat(latents, 0)
    del encoder, surround
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    chains = _chains(names, frames, yaw)
    switches = _same_frame(names, frames, yaw)
    train_chains = []
    for chain in chains:
        usable = [index for index in chain if not bool(hold[index])]
        if len(usable) >= 2:
            train_chains.append(usable)
    forward_chain = []
    oblique_chain = []
    for chain in chains:
        if names[chain[0]] != dense:
            continue
        key = _yaw_key(yaw[chain[0]])
        if key == 0:
            forward_chain = chain
        elif key == 1:
            oblique_chain = chain
    print(
        f"同向链 {len(train_chains)}  换向组 {len(switches)}  "
        f"前向 {len(forward_chain)}  斜向 {len(oblique_chain)}",
        flush=True,
    )
    tokens = tokens.to(device)
    latents = latents.to(device)
    yaw = yaw.to(device)
    image = image.to(device)
    model.time_slot = 3
    model.train()
    view = torch.zeros(4, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0,
    )
    model.eval()
    base_color, base_edge = _follow(model, codec, mean, std, tokens, latents, yaw, forward_chain, view[:1])
    once_color, once_edge = _once(model, codec, mean, std, tokens, latents, yaw, forward_chain, view[:1])
    base_open = _open_color(
        model, codec, mean, std, tokens, latents, yaw,
        [index for index in forward_chain[:: max(len(forward_chain) // 6, 1)]], view[:1],
    )
    hold_color, hold_edge = _follow(model, codec, mean, std, tokens, latents, yaw, oblique_chain, view[:1])
    print(
        f"闭合 前向颜色 {base_color:.4f}  边缘比 {base_edge:.3f}  纯噪声颜色 {once_color:.4f}  边缘比 {once_edge:.3f}  "
        f"开场 {base_open:.4f}  斜向颜色 {hold_color:.4f}  边缘比 {hold_edge:.3f}",
        flush=True,
    )
    best = once_edge
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 240
    for step in range(1, steps + 1):
        model.train()
        prev_ids = []
        cur_ids = []
        levels = []
        own = []
        for _ in range(2):
            chain = train_chains[int(torch.randint(0, len(train_chains), ()).item())]
            slot = int(torch.randint(1, len(chain), ()).item())
            prev_ids.append(chain[slot - 1])
            cur_ids.append(chain[slot])
            levels.append(CRUISE_NOISE)
            own.append(len(own) == 1)
        group = switches[int(torch.randint(0, len(switches), ()).item())]
        pool = [index for index in group if not bool(hold[index])] or group
        dst = pool[int(torch.randint(0, len(pool), ()).item())]
        src = dst
        while _yaw_key(yaw[src]) == _yaw_key(yaw[dst]):
            src = group[int(torch.randint(0, len(group), ()).item())]
        prev_ids.append(src)
        cur_ids.append(dst)
        levels.append(SWITCH_NOISE)
        own.append(False)
        cur_ids.append(cur_ids[0])
        prev_ids.append(cur_ids[-1])
        levels.append(1.0)
        own.append(False)
        level = torch.tensor(levels, device=device)
        prev = latents[prev_ids].clone()
        if own[1]:
            with torch.no_grad():
                prev[1:2] = sample(
                    model, prev[1:2].shape, tokens[prev_ids[1]:prev_ids[1] + 1, None], view[:1],
                    noise=torch.randn_like(prev[1:2]), yaw=yaw[prev_ids[1]:prev_ids[1] + 1],
                )
        epsilon = torch.randn_like(prev)
        scale = level.view(-1, 1, 1, 1, 1)
        # fix below if typo
        latent = latents[cur_ids]
        vision = tokens[cur_ids, None]
        yaw_b = yaw[cur_ids]
        z = (1.0 - level.view(-1, 1, 1, 1, 1)) * prev + level.view(-1, 1, 1, 1, 1) * epsilon
        velocity = model(z, level, torch.zeros_like(level), vision, view, yaw=yaw_b)
        pred = z - level.view(-1, 1, 1, 1, 1) * velocity
        photo, color = _photo(codec, pred, image[cur_ids, None], std, mean)
        loss = (pred - latent).abs().mean() + photo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            model.eval()
            score, ratio = _follow(model, codec, mean, std, tokens, latents, yaw, forward_chain, view[:1])
            opened = _open_color(
                model, codec, mean, std, tokens, latents, yaw,
                [index for index in forward_chain[:: max(len(forward_chain) // 6, 1)]], view[:1],
            )
            oblique, oblique_edge = _follow(
                model, codec, mean, std, tokens, latents, yaw, oblique_chain, view[:1],
            )
            print(
                f"巡航 {step}/{steps}  颜色 {float(color):.4f}  前向 {score:.4f}  边缘比 {ratio:.3f}  "
                f"纯噪声 {opened:.4f}  斜向 {oblique:.4f}  边缘比 {oblique_edge:.3f}",
                flush=True,
            )
            if ratio > best + 0.02 and score < once_color + 0.01 and opened < base_open + 0.02:
                best = ratio
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 8 and step >= 120:
                print("闭合边缘不再提高，停止", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    final_color, final_edge = _follow(model, codec, mean, std, tokens, latents, yaw, forward_chain, view[:1])
    final_open = _open_color(
        model, codec, mean, std, tokens, latents, yaw,
        [index for index in forward_chain[:: max(len(forward_chain) // 6, 1)]], view[:1],
    )
    print(
        f"采用前向边缘比 {final_edge:.3f}  纯噪声边缘比 {once_edge:.3f}  颜色 {final_color:.4f}  开场 {final_open:.4f}",
        flush=True,
    )
    shots = []
    with torch.no_grad():
        carried = None
        picked = forward_chain[:1] + forward_chain[-2:]
        seen = set()
        for index in forward_chain:
            level = 1.0 if carried is None else CRUISE_NOISE
            pred = _step(
                model, carried, tokens[index:index + 1, None], yaw[index:index + 1], view[:1], level,
                latents[index:index + 1].shape,
            )
            carried = pred.detach()
            if index in picked and index not in seen:
                shots.append(codec.decode(pred.float() * std + mean).clamp(0, 1)[0, 0].cpu())
                shots.append(image[index].cpu())
                seen.add(index)
    side = next(chain for chain in chains if names[chain[0]] == dense and _yaw_key(float(yaw[chain[0]].cpu())) == 2)
    with torch.no_grad():
        left = sample(
            model, latents[forward_chain[0]:forward_chain[0] + 1].shape,
            tokens[forward_chain[0]:forward_chain[0] + 1, None], view[:1],
            noise=torch.randn_like(latents[forward_chain[0]:forward_chain[0] + 1]),
            yaw=yaw[forward_chain[0]:forward_chain[0] + 1],
        )
        right = sample(
            model, latents[side[0]:side[0] + 1].shape,
            tokens[side[0]:side[0] + 1, None], view[:1],
            noise=torch.randn_like(latents[side[0]:side[0] + 1]),
            yaw=yaw[side[0]:side[0] + 1],
        )
        gap = float((left - right).abs().mean())
    print(f"前与左的潜变量差 {gap:.4f}", flush=True)
    if shots:
        strip = torch.cat([shot.permute(1, 2, 0) for shot in shots], dim=1)
        Image.fromarray((strip.clamp(0, 1).numpy() * 255).astype("uint8")).save(ROOT / "outputs" / "cruise_fit.png")
    if final_edge < once_edge + 0.04 or final_color > once_color + 0.01 or final_open > base_open + 0.02 or gap < 0.04:
        print("短区间没有明显变清晰，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["cruise_noise"] = CRUISE_NOISE
    source["switch_noise"] = SWITCH_NOISE
    dest = ROOT / "outputs" / "sbzrv_cruise.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
