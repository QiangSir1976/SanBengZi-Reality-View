"""Train the view network so one decoded sample shows the street.

The picture is the codec round-trip of that network. Rays only choose which
encoded neighborhood each cell may read. The soft target is not displayed.
"""

from __future__ import annotations

import math

import cv2
import torch
from PIL import Image

from .config import ROOT
from .encoder import DinoV2Encoder, patch_tokens
from .infer import sample
from .rays import compose, letterbox_image, project_view, rigs


RING = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)


def _stamps(log: str, kind: str) -> list[int]:
    path = ROOT / "data" / "av2" / log / f"{kind}_stamps.txt"
    return [int(line) for line in path.read_text(encoding="utf-8").split() if line]


def _nearest(stamps: list[int], stamp: int) -> int:
    lo, hi = 0, len(stamps)
    while lo < hi:
        mid = (lo + hi) // 2
        if stamps[mid] < stamp:
            lo = mid + 1
        else:
            hi = mid
    choices = []
    if lo < len(stamps):
        choices.append(stamps[lo])
    if lo > 0:
        choices.append(stamps[lo - 1])
    return min(choices, key=lambda item: abs(item - stamp))


def _p99(image: torch.Tensor) -> float:
    gray = image.float().mean(dim=-3, keepdim=True)
    dx = (gray[..., :, 1:] - gray[..., :, :-1]).abs()
    return float(torch.quantile(dx.flatten(), 0.99))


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


def _bottom_rgb(image: torch.Tensor) -> list[float]:
    paint = image[..., -48:, :].float().mean(dim=(-2, -1)).flatten()
    return [round(float(item), 3) for item in paint[:3]]


def _load_views(log: str, frame: int):
    front = _stamps(log, "front")
    stamp = front[int(frame)]
    fulls = []
    boxed = []
    sizes = []
    folder = ROOT / "data" / "av2" / log / "cameras"
    for camera in RING:
        path = folder / camera / f"{_nearest(_stamps(log, camera), stamp)}.jpg"
        reduced = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
        full = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if reduced is None or full is None:
            raise RuntimeError(f"读不到相机画面 {path}")
        reduced = cv2.cvtColor(reduced, cv2.COLOR_BGR2RGB)
        full = cv2.cvtColor(full, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(reduced).permute(2, 0, 1).contiguous()
        boxed.append(letterbox_image(tensor, 256))
        sizes.append((reduced.shape[1], reduced.shape[0]))
        fulls.append(torch.from_numpy(full))
    return fulls, torch.stack(boxed, 0), torch.tensor(sizes, dtype=torch.int32)


def _ensure_road(pack):
    path = ROOT / "outputs" / "road_targets.pt"
    yaw = pack["yaw"].float()
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["image"].shape[0] == yaw.shape[0] and torch.allclose(saved["yaw"].float(), yaw):
            print(f"路面目标 {path}", flush=True)
            return saved
    table = rigs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    photos, images, sizes = [], [], []
    names = pack["log"]
    frames = pack["frame"]
    for index, name in enumerate(names):
        fulls, boxed, src_wh = _load_views(name, int(frames[index]))
        rig = {key: value.to(device) if torch.is_tensor(value) else value for key, value in table[name].items()}
        picture = compose(fulls, float(yaw[index]), rig, pitch=0.0).cpu()
        photos.append((boxed.clamp(0, 1) * 255).round().to(torch.uint8))
        images.append(picture.half())
        sizes.append(src_wh)
        if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(names):
            print(f"路面目标 {index + 1}/{len(names)}", flush=True)
    saved = {
        "photos": torch.stack(photos),
        "image": torch.stack(images),
        "src_wh": torch.stack(sizes),
        "yaw": yaw,
    }
    torch.save(saved, path)
    print(f"已保存 {path}", flush=True)
    return saved


def _proj_for(yaw, src_wh, rig, device):
    return project_view(float(yaw), 0.0, rig, src_wh.to(device))


def _stack_proj(items):
    return tuple(torch.cat([item[index] for item in items], 0) for index in range(7))


def _read(photos: torch.Tensor, proj, which: str) -> torch.Tensor:
    grid, score, valid, ground_grid, ground_score, ground_valid, _aim = proj
    choice = {
        "dir": (grid, score, valid),
        "ground": (ground_grid, ground_score, ground_valid),
    }[which]
    grid, score, valid = choice
    batch, cameras, channels, height, width = photos.shape
    sampled = torch.nn.functional.grid_sample(
        photos.reshape(batch * cameras, channels, height, width),
        grid.reshape(batch * cameras, height, width, 2),
        mode="bilinear", padding_mode="zeros", align_corners=True,
    ).reshape(batch, cameras, channels, height, width)
    logits = score.masked_fill(valid < 0.5, -1.0e4) * 4.0
    weight = torch.softmax(logits, dim=1)
    none = valid.sum(dim=1, keepdim=True) < 0.5
    weight = torch.where(none, torch.zeros_like(weight), weight)
    return (weight[:, :, None] * sampled).sum(dim=1)


def _shown(model, codec, photos, proj):
    rgb = model.scene(photos, proj)
    return codec.decode(codec.encode(rgb[:, None]))


def _score(model, codec, photos, image, yaws, sizes, rigs_of, device):
    model.eval()
    color = made = wanted = spike = ground = 0.0
    with torch.no_grad():
        for index in range(photos.shape[0]):
            rig = rigs_of(index)
            proj = _proj_for(float(yaws[index]), sizes[index], rig, device)
            batch = photos[index:index + 1].float().div(255.0).to(device)
            pred = _shown(model, codec, batch, proj).clamp(0, 1)
            goal = image[index:index + 1, None].to(device)
            color += float((pred - goal).abs().mean())
            made += _p99(pred)
            wanted += _p99(goal)
            spike += _spike(pred, goal)
            ground += float((pred[..., -48:, :] - goal[..., -48:, :]).abs().mean())
    model.train()
    count = max(photos.shape[0], 1)
    return color / count, made / max(wanted, 1e-6), spike / count, ground / count


def _save_strip(path, shots):
    strip = torch.cat([shot.permute(1, 2, 0).cpu() for shot in shots], dim=1)
    array = (strip.clamp(0, 1).numpy() * 255).astype("uint8")
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(array).save(tmp)
    tmp.replace(path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    from .cockpit import _runtime

    source_path = ROOT / "outputs" / "sbzrv_form.pt"
    warm = ROOT / "outputs" / "sbzrv_scene.pt"
    if warm.is_file():
        probe = torch.load(warm, map_location="cpu", weights_only=False)
        if probe.get("scene_ready"):
            source_path = warm
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    codec, model, mean, std = _runtime(source_path, device)
    groups = {}
    for name, param in model.named_parameters():
        head = name.split(".")[0]
        groups[head] = groups.get(head, 0) + param.numel()
    trunk = sum(count for name, count in groups.items() if name in ("blocks", "patch", "time", "view", "final", "final_norm", "final_ada", "vision"))
    fine = model.fine_pixels.weight.detach().abs().mean()
    cross = torch.stack([
        param.detach().abs().mean()
        for name, param in model.named_parameters()
        if name.endswith("cross_fine.proj.weight")
    ]).mean()
    print(
        f"主干约 {trunk / 1e6:.1f}M  视角网络 {groups.get('scene', 0) / 1e6:.2f}M  "
        f"像素支路 {float(fine):.2e}  细交叉 {float(cross):.4f}",
        flush=True,
    )
    pack = torch.load(ROOT / "outputs" / "orbit_targets.pt", map_location="cpu", weights_only=False)
    road = _ensure_road(pack)
    photos = road["photos"]
    image = road["image"].float()
    src_wh = road["src_wh"]
    yaw = pack["yaw"].float()
    names = pack["log"]
    frames = pack["frame"]
    surround = pack["surround"].float()
    orbit = pack["image"].float()
    table = rigs()
    cache = {}

    def rig_of(name):
        if name not in cache:
            cache[name] = {key: value.to(device) if torch.is_tensor(value) else value for key, value in table[name].items()}
        return cache[name]

    dense = names[0]
    late = max(int(frames[index]) for index, name in enumerate(names) if name == dense)
    picks = []
    for want in (0.0, math.pi / 2, math.pi, math.pi / 4):
        for index, name in enumerate(names):
            if name == dense and abs(float(yaw[index]) - want) < 0.05 and int(frames[index]) != late:
                picks.append(index)
                break
    encoder = DinoV2Encoder().to(device).eval()
    base_shots = []
    with torch.no_grad():
        shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
        view = torch.zeros(1, dtype=torch.long, device=device)
        for index in picks:
            batch = surround[index].to(device)
            tokens = encoder.forward_images(batch, pooled=False)
            pixels = patch_tokens(batch)
            torch.manual_seed(0)
            noise = torch.randn(shape, device=device)
            latent = sample(
                model, shape, tokens.reshape(1, 1, -1, 768), view,
                noise=noise, yaw=yaw[index:index + 1].to(device), pixels=pixels.reshape(1, 1, -1, 768),
            )
            old = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0]
            boxed = photos[index].float().div(255.0)[None].to(device)
            proj = _proj_for(float(yaw[index]), src_wh[index], rig_of(names[index]), device)
            formed = _read(boxed, proj, "dir")[0]
            goal = image[index]
            print(
                f"方位 {math.degrees(float(yaw[index])):5.0f}  "
                f"旧边缘 {_p99(old):.3f}  目标边缘 {_p99(goal):.3f}  环视边缘 {_p99(orbit[index]):.3f}  "
                f"重投影 {_p99(formed):.3f}  对齐 {float((formed.cpu() - goal).abs().mean()):.3f}  "
                f"旧底 {_bottom_rgb(old)}  目标底 {_bottom_rgb(goal)}",
                flush=True,
            )
            base_shots.extend((old.cpu(), formed.cpu(), goal))
            roundtrip = codec.decode(codec.encode(goal[None, None].to(device))).clamp(0, 1)[0, 0]
            print(f"  解码器保留边缘 {_p99(roundtrip) / max(_p99(goal), 1e-6):.3f}", flush=True)
    del encoder
    torch.cuda.empty_cache()
    _save_strip(ROOT / "outputs" / "scene_base.png", base_shots)
    center = float((base_shots[1][:, 96:160, 96:160] - base_shots[2][:, 96:160, 96:160]).abs().mean())
    print(f"正前方中心对齐 {center:.3f}", flush=True)
    if center > 0.35:
        print("射线没有对上画面，停止训练", flush=True)
        return

    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.scene.parameters():
        param.requires_grad_(True)
    codec.eval()
    for param in codec.parameters():
        param.requires_grad_(False)
    model.use_scene = True
    model._scene_parts = (codec, mean, std)
    model.train()
    hold = (yaw - (math.pi / 4.0)).abs() < 0.05
    hold = hold | torch.tensor([name == dense and int(frame) == late for name, frame in zip(names, frames)])
    train_ids = torch.nonzero(~hold, as_tuple=False).flatten()
    hold_ids = torch.nonzero(hold, as_tuple=False).flatten()
    print(f"训练 {int(train_ids.shape[0])}  留出 {int(hold_ids.shape[0])}", flush=True)

    def subset(ids):
        return photos[ids], image[ids], yaw[ids], src_wh[ids], [names[int(i)] for i in ids]

    train_p, train_i, train_y, train_s, train_n = subset(train_ids)
    hold_p, hold_i, hold_y, hold_s, hold_n = subset(hold_ids)

    def rigs_of_hold(index):
        return rig_of(hold_n[index])

    opt = torch.optim.AdamW(
        model.scene.parameters(),
        lr=3e-4 if source.get("scene_ready") else 1e-3,
        betas=(0.9, 0.95), weight_decay=0.0,
    )
    base_color, base_edge, base_spike, base_ground = _score(
        model, codec, hold_p, hold_i, hold_y, hold_s, rigs_of_hold, device,
    )
    print(
        f"留出颜色 {base_color:.4f}  强边缘 {base_edge:.3f}  新边 {base_spike:.4f}  近处 {base_ground:.4f}",
        flush=True,
    )
    best = -1.0e9
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 120 if source.get("scene_ready") else 280
    for step in range(1, steps + 1):
        choice = torch.randint(0, train_p.shape[0], (4,))
        batch = train_p[choice].float().div(255.0).to(device)
        target = train_i[choice, None].to(device)
        proj = _stack_proj([
            _proj_for(float(train_y[int(item)]), train_s[int(item)], rig_of(train_n[int(item)]), device)
            for item in choice
        ])
        rgb = model.scene(batch, proj)
        shown = codec.decode(codec.encode(rgb[:, None]))
        color = (shown - target).abs().mean() + 0.25 * (rgb - target).abs().mean()
        px, py = _grads(shown)
        tx, ty = _grads(target)
        wx = tx.abs() / tx.abs().mean().clamp_min(1e-4)
        wy = ty.abs() / ty.abs().mean().clamp_min(1e-4)
        edges = ((px - tx).abs() * wx).mean() + ((py - ty).abs() * wy).mean()
        tint = (target - target.mean(dim=-3, keepdim=True)).abs().sum(dim=-3, keepdim=True)
        tint = tint / tint.mean().clamp_min(1e-4)
        delta = (shown - shown.mean(dim=-3, keepdim=True)) - (target - target.mean(dim=-3, keepdim=True))
        chroma = (delta.abs() * tint).mean()
        loss = color + 6.0 * edges + 4.0 * chroma
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.scene.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score, ratio, spike, ground = _score(
                model, codec, hold_p, hold_i, hold_y, hold_s, rigs_of_hold, device,
            )
            quality = ratio - 3.0 * max(0.0, score - 0.055) - 3.0 * max(0.0, ground - 0.04)
            print(
                f"视角 {step}/{steps}  颜色 {float(color):.4f}  边缘 {float(edges):.4f}  色度 {float(chroma):.4f}  "
                f"留出 {score:.4f}  强边缘 {ratio:.3f}  新边 {spike:.4f}  近处 {ground:.4f}",
                flush=True,
            )
            if quality > best and spike < 0.02:
                best = quality
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if step >= 120 and stale >= 8:
                print("留出画面不再变清楚，停止", flush=True)
                break
    model.load_state_dict(best_state)
    model.eval()
    shots = []
    bottoms = None
    with torch.no_grad():
        for index in picks:
            boxed = photos[index].float().div(255.0)[None].to(device)
            proj = _proj_for(float(yaw[index]), src_wh[index], rig_of(names[index]), device)
            pred = _shown(model, codec, boxed, proj).clamp(0, 1)[0, 0].cpu()
            shots.extend((pred, image[index]))
            if bottoms is None:
                bottoms = (_bottom_rgb(pred), _bottom_rgb(image[index]))
                pitched = project_view(float(yaw[index]), 15.0, rig_of(names[index]), src_wh[index].to(device))
                other = _shown(model, codec, boxed, pitched).clamp(0, 1)[0, 0].cpu()
                print(f"俯仰 0 与 15 度画面差 {float((pred - other).abs().mean()):.4f}", flush=True)
    _save_strip(ROOT / "outputs" / "scene_fit.png", shots)
    print(f"对照图 outputs/scene_fit.png  生成底 {bottoms[0]}  目标底 {bottoms[1]}", flush=True)
    final_color, final_edge, final_spike, final_ground = _score(
        model, codec, hold_p, hold_i, hold_y, hold_s, rigs_of_hold, device,
    )
    print(
        f"采用强边缘 {final_edge:.3f}  原先 {base_edge:.3f}  颜色 {final_color:.4f}  "
        f"新边 {final_spike:.4f}  近处 {final_ground:.4f}",
        flush=True,
    )
    sky = bottoms[0][2] > bottoms[0][0] + 0.12 and bottoms[0][2] > 0.62
    if final_edge < 0.50 or final_color > 0.07 or final_spike >= 0.02 or final_ground > 0.055 or sky:
        print("生成画面还不够清晰，不替换权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    source["scene_ready"] = True
    source["scene_edge"] = final_edge
    source["scene_model"] = True
    dest = ROOT / "outputs" / "sbzrv_scene.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
