"""Train the local latent inside the one-step velocity.

Each output pixel reads the camera color facing that way, including the
ground. A small convolution turns that color into the clean latent.
The velocity is noise minus this latent, so the sample is the latent.
"""

from __future__ import annotations

import math

import cv2
import torch
from PIL import Image

from .config import ROOT
from .forward_demo import RING, _nearest, _stamps
from .infer import sample
from .rays import project_square, rigs, square_tensor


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


def _bottom(pred: torch.Tensor, goal: torch.Tensor) -> float:
    return float((pred[..., -48:, :].mean(dim=(-2, -1)) - goal[..., -48:, :].mean(dim=(-2, -1))).abs().mean())


def _unit(sheet, device):
    image = sheet.to(device=device)
    if image.dtype == torch.uint8:
        return image.float().div(255.0)
    return image.float()


def _project(yaw, name, rig_of):
    parts = project_square(float(yaw), 0.0, rig_of[name], size=512)
    packed = []
    for part in parts:
        part = torch.nan_to_num(part, nan=0.0, posinf=0.0, neginf=0.0)
        if part.shape[-1] == 2:
            part = part.clamp(-2.0, 2.0)
        packed.append(part)
    return tuple(packed)


def _sharp_photos(names, frames):
    """Full-resolution encoder squares. The reduced 256 cache is softer than the road target."""
    cache = {}
    sheets = []
    for name, frame in zip(names, frames):
        key = (name, int(frame))
        if key not in cache:
            stamp = _stamps(name, "front")[int(frame)]
            folder = ROOT / "data" / "av2" / name / "cameras"
            cameras = []
            for camera in RING:
                path = folder / camera / f"{_nearest(_stamps(name, camera), stamp)}.jpg"
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"读不到相机画面 {path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cameras.append(square_tensor(torch.from_numpy(rgb), 512))
            cache[key] = (torch.stack(cameras, 0).clamp(0, 1) * 255).round().to(torch.uint8)
            print(f"清晰相机 {len(cache)}", flush=True)
        sheets.append(cache[key])
    return torch.stack(sheets, 0)


def _score(model, codec, mean, std, image, yaw, photos, names, rig_of, view, shape):
    model.eval()
    color = 0.0
    made = 0.0
    wanted = 0.0
    spike = 0.0
    ground = 0.0
    device = next(model.parameters()).device
    vision = torch.zeros(1, 1, 1, 768, device=device)
    with torch.no_grad():
        for index in range(image.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            latent = sample(
                model, shape, vision, view,
                noise=noise, yaw=yaw[index:index + 1].to(device),
                photos=_unit(photos[index:index + 1], device),
                view_proj=_project(yaw[index], names[index], rig_of),
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            goal = image[index:index + 1, None].to(device).float()
            color += float((picture - goal).abs().mean())
            made += float(_p99(picture))
            wanted += float(_p99(goal))
            spike += _spike(picture, goal)
            ground += _bottom(picture, goal)
    model.train()
    count = max(image.shape[0], 1)
    return color / count, made / max(wanted, 1e-6), spike / count, ground / count


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_form.pt"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    run_path = ROOT / "outputs" / "sbzrv_flow_run.pt"
    if run_path.is_file():
        previous = torch.load(run_path, map_location="cpu", weights_only=False)
        own = model.state_dict()
        taken = {
            key: value for key, value in previous["model"].items()
            if key.startswith("ray_local") and key in own and own[key].shape == value.shape
        }
        if len(taken) >= 6:
            model.load_state_dict(taken, strict=False)
            print(f"接上局部权重 {len(taken)}", flush=True)
        else:
            print("局部卷积对不上，从头训练", flush=True)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("ray_local"))
    for param in codec.parameters():
        param.requires_grad_(False)
    codec.eval()
    orbit = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    road = torch.load(ROOT / "outputs" / "road_targets.pt", map_location="cpu", weights_only=False)
    if not torch.allclose(orbit["yaw"].float(), road["yaw"].float(), atol=1e-4):
        raise RuntimeError("路面目标和环视样本的方位对不上")
    names = list(orbit["log"])
    frames = orbit["frame"]
    surround = _sharp_photos(names, frames)
    image = road["image"]
    yaw = orbit["yaw"].float()
    table = rigs()
    rig_of = {
        name: {key: value.to(device) if torch.is_tensor(value) else value for key, value in table[name].items()}
        for name in set(names)
    }
    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()
    print(f"训练 {int(train_ids.shape[0])}  留出 {int(hold_ids.shape[0])}", flush=True)

    def take(ids):
        chosen = ids.tolist()
        return image[ids], yaw[ids], surround[ids], [names[item] for item in chosen]

    train_i, train_y, train_f, train_names = take(train_ids)
    hold_i, hold_y, hold_f, hold_names = take(hold_ids)
    model.use_rays = False
    model.use_scene = False
    model.use_ray_cond = False
    model.use_local = True
    model.train()
    view = torch.zeros(1, dtype=torch.long, device=device)
    vision = torch.zeros(1, 1, 1, 768, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    opt = torch.optim.AdamW(model.ray_local.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    base_color, base_edge, base_spike, base_ground = _score(
        model, codec, mean, std, hold_i, hold_y, hold_f, hold_names, rig_of, view, shape,
    )
    print(
        f"留出颜色 {base_color:.4f}  强边缘 {base_edge:.3f}  新边 {base_spike:.4f}  近处 {base_ground:.4f}",
        flush=True,
    )
    best = base_edge - 3.0 * max(0.0, base_color - 0.06) - 3.0 * max(0.0, base_ground - 0.045)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    steps = 200
    for step in range(1, steps + 1):
        choice = int(torch.randint(0, train_i.shape[0], (1,)))
        target = train_i[choice:choice + 1, None].to(device).float()
        sheet = _unit(train_f[choice:choice + 1], device)
        epsilon = torch.randn(shape, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            velocity = model(
                epsilon, torch.ones(1, device=device), torch.zeros(1, device=device),
                vision, view, yaw=train_y[choice:choice + 1].to(device),
                photos=sheet, view_proj=_project(train_y[choice], train_names[choice], rig_of),
            )
            pred = epsilon - velocity
            decoded = codec.decode(pred.float() * std + mean)
        with torch.no_grad():
            clean = (codec.encode(target) - mean) / std
        color = (decoded - target).abs().mean()
        latent = (pred - clean).abs().mean()
        px, py = _grads(decoded)
        tx, ty = _grads(target)
        edges = (px - tx).abs().mean() + (py - ty).abs().mean()
        tint = (target - target.mean(dim=-3, keepdim=True)).abs()
        tint = tint / tint.mean().clamp_min(1e-3)
        chroma = ((decoded - target).abs() * tint).mean()
        loss = color + 4.0 * chroma + 10.0 * edges
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.ray_local.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score, ratio, spike, ground = _score(
                model, codec, mean, std, hold_i, hold_y, hold_f, hold_names, rig_of, view, shape,
            )
            quality = ratio - 3.0 * max(0.0, score - 0.06) - 3.0 * max(0.0, ground - 0.045)
            print(
                f"潜码 {step}/{steps}  颜色 {float(color):.4f}  色彩 {float(chroma):.4f}  边缘 {float(edges):.4f}  "
                f"留出 {score:.4f}  强边缘 {ratio:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
                flush=True,
            )
            if step >= 20 and spike < 0.02 and quality > best:
                best = quality
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    score, ratio, spike, ground = _score(
        model, codec, mean, std, hold_i, hold_y, hold_f, hold_names, rig_of, view, shape,
    )
    model.eval()
    shown = []
    bottoms = []
    wanted = (0.0, math.pi / 2, math.pi, math.pi / 4)
    with torch.no_grad():
        for mark in wanted:
            bank_y = train_y if abs(mark - math.pi / 4) > 0.1 else hold_y
            bank_i = train_i if abs(mark - math.pi / 4) > 0.1 else hold_i
            bank_f = train_f if abs(mark - math.pi / 4) > 0.1 else hold_f
            bank_n = train_names if abs(mark - math.pi / 4) > 0.1 else hold_names
            index = int((bank_y - mark).abs().argmin())
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            sheet = _unit(bank_f[index:index + 1], device)
            latent = sample(
                model, shape, vision, view, noise=noise,
                yaw=bank_y[index:index + 1].to(device),
                photos=sheet, view_proj=_project(bank_y[index], bank_n[index], rig_of),
            )
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0]
            goal = bank_i[index].to(device).float()
            bottoms.append(picture[:, -48:].mean(dim=(1, 2)).tolist())
            shown.append(torch.cat((picture, goal), dim=-1).cpu())
    strip = torch.cat(shown, dim=-2)
    array = (strip.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
    out = ROOT / "outputs" / "flow_fit.png"
    tmp = out.with_suffix(".tmp.png")
    Image.fromarray(array).save(tmp)
    tmp.replace(out)
    bottom = bottoms[0]
    sky = bottom[2] > bottom[0] + 0.08 and bottom[2] > 0.55
    ready = ratio >= 0.70 and score <= 0.06 and ground <= 0.05 and spike < 0.02 and not sky
    print(
        f"最终留出 {score:.4f}  强边缘 {ratio:.3f}  新边 {spike:.4f}  近处 {ground:.4f}  "
        f"底色 {bottom[0]:.3f} {bottom[1]:.3f} {bottom[2]:.3f}",
        flush=True,
    )
    kept = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = dict(source)
    payload["model"] = kept
    payload["flow_ready"] = False
    payload["scene_model"] = True
    payload["flow_edge"] = ratio
    payload["flow_color"] = score
    stored = 0.0
    if run_path.is_file():
        stored = float(torch.load(run_path, map_location="cpu", weights_only=False).get("flow_edge", 0.0))
    if ratio + 1e-6 < stored:
        print(f"这一轮强边缘 {ratio:.3f} 低于已有 {stored:.3f}，权重未覆盖", flush=True)
        return
    torch.save(payload, run_path)
    if not ready:
        print("生成画面还不够清晰，权重未替换", flush=True)
        return
    payload["flow_ready"] = True
    torch.save(payload, ROOT / "outputs" / "sbzrv_flow.pt")
    print("已保存 sbzrv_flow.pt", flush=True)


if __name__ == "__main__":
    main()
