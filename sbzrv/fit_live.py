"""Fit the one-step sampler to this drive, one camera tick at a time.

The saved mean-flow only saw four instants, 0.5 s apart. Live playback asks
for every 20 Hz tick, and those ticks fell apart into a smear. This pass
keeps that same one-step map and teaches it the overhead view at ticks spread
through the eight-second drive. Frames held out of the update are the check
that the picture follows the cameras rather than memorizing the training ticks.
"""

from __future__ import annotations

import torch

from .config import ROOT
from .encoder import DinoV2Encoder
from .infer import sample
from .meanflow import endpoint_loss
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


def _holdout_error(model, codec, mean, std, vision, drive, view, shape):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for index in range(vision.shape[0]):
            torch.manual_seed(0)
            noise = torch.randn(shape, device=vision.device)
            latent = sample(model, shape, vision[index:index + 1, None], view, noise=noise)
            picture = codec.decode(latent.float() * std + mean).clamp(0, 1)
            total += float((picture - drive[index:index + 1, None]).abs().mean())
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
    pack = torch.load(ROOT / "outputs" / "live_targets.pt", map_location="cpu", weights_only=False)
    surround, drive = pack["surround"], pack["drive"]
    encoder = DinoV2Encoder().to(device).eval()
    seen = []
    with torch.no_grad():
        for index in range(surround.shape[0]):
            tokens = encoder.forward_images(surround[index].to(device))
            seen.append(tokens.reshape(-1, tokens.shape[-1]).cpu())
    vision = torch.stack(seen)
    hold_ids = [4, 12, 20, 28, 36]
    train_ids = [index for index in range(vision.shape[0]) if index not in hold_ids]
    cache = torch.load(
        ROOT / "outputs" / "cache_av2_s8_f4_256_street.pt",
        map_location="cpu",
        weights_only=False,
    )
    train_vision = torch.cat((vision[train_ids], cache["vision"].reshape(-1, vision.shape[-2], vision.shape[-1])), 0)
    train_drive = torch.cat((drive[train_ids], cache["drive"].reshape(-1, 3, 256, 256)), 0)
    train_vision = train_vision.to(device)
    train_drive = train_drive.to(device)
    hold_vision = vision[hold_ids].to(device)
    hold_drive = drive[hold_ids].to(device)
    del encoder, surround, cache
    model.time_slot = 3
    model.train()
    view = torch.zeros(4, dtype=torch.long, device=device)
    shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95))
    baseline = _holdout_error(model, codec, mean, std, hold_vision, hold_drive, view[:1], shape)
    print(f"留出 {baseline:.4f}", flush=True)
    best = baseline
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stale = 0
    steps = 320
    for step in range(1, steps + 1):
        choice = torch.randint(0, train_vision.shape[0], (4,), device=device)
        target = train_drive[choice, None]
        tokens = train_vision[choice, None]
        with torch.no_grad():
            latent = (codec.encode(target) - mean) / std
        jump, _raw, pred = endpoint_loss(model, latent, tokens, view)
        photo, color = _photo(codec, pred, target, std, mean)
        loss = jump + photo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            score = _holdout_error(model, codec, mean, std, hold_vision, hold_drive, view[:1], shape)
            print(f"拟合 {step}/{steps}  像素 {float(color):.4f}  留出 {score:.4f}", flush=True)
            if score + 0.0005 < best:
                best = score
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= 4 and step >= 80:
                print("留出误差不再下降，停止", flush=True)
                break
    model.load_state_dict(best_state)
    final = _holdout_error(model, codec, mean, std, hold_vision, hold_drive, view[:1], shape)
    print(f"采用留出 {final:.4f}  原先 {baseline:.4f}", flush=True)
    if final + 0.002 >= baseline:
        print("留出没有明显变好，不替换实车权重", flush=True)
        return
    source["model"] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    dest = ROOT / "outputs" / "sbzrv_live.pt"
    torch.save(source, dest)
    print(f"已保存 {dest}", flush=True)


if __name__ == "__main__":
    main()
