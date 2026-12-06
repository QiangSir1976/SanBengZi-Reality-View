"""Train the driving head on frozen vision features.

The picture network stays at outputs/sbzrv.pt. Its pixels are not a target
and not an input. Labels are the ego-frame future path from Argoverse 2 pose.
Six clips train the head. The last two stay out of the optimizer so the
reported meters are not the clips the weights just memorized.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from .config import ROOT
from .drive_policy import DEPTH, HEADS, HIDDEN, DrivePolicy
from .vehicle import SanBengZi, load_picture


TRAIN = (0, 1, 2, 3, 4, 5)
HOLDOUT = (6, 7)


def _displacement(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).norm(dim=-1)


@torch.no_grad()
def _report(drive: DrivePolicy, vision: torch.Tensor, target: torch.Tensor, gear: torch.Tensor, index) -> dict:
    drive.eval()
    device = next(drive.parameters()).device
    chosen = list(index)
    out = drive(vision[chosen].to(device))
    step = _displacement(out.waypoints, target[chosen].to(device))
    return {
        "ade": float(step.mean()),
        "fde": float(step[:, -1].mean()),
        "gear_correct": float((out.gear_logits.argmax(-1) == gear[chosen].to(device)).float().mean()),
        "waypoints": out.waypoints.detach().cpu(),
    }


def _mean_baseline(target: torch.Tensor) -> dict:
    """Holdout error of repeating the average training path."""
    mean = target[list(TRAIN)].mean(dim=0, keepdim=True)
    hold = target[list(HOLDOUT)]
    step = _displacement(mean.expand_as(hold), hold)
    return {"ade": float(step.mean()), "fde": float(step[:, -1].mean())}


def train(picture, vision, target, gear, steps: int, lr: float, device: torch.device, train_index, holdout=()):
    sentinel = picture.final.weight.detach().cpu().clone()
    drive = DrivePolicy().to(device)
    vehicle = SanBengZi(picture, drive)
    opt = torch.optim.AdamW(drive.parameters(), lr=lr, weight_decay=1e-4)
    index = torch.tensor(list(train_index), dtype=torch.long)
    best_state = None
    best_ade = float("inf")
    best_step = 0
    stale = 0
    for step in range(1, steps + 1):
        drive.train()
        opt.zero_grad(set_to_none=True)
        out = vehicle.actions(vision[index].to(device))
        step_error = _displacement(out.waypoints, target[index].to(device))
        loss = step_error.mean() + 0.25 * step_error[:, -1].mean()
        loss = loss + 0.05 * F.cross_entropy(out.gear_logits, gear[index].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(drive.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 20 == 0 or step == steps:
            seen = _report(drive, vision, target, gear, train_index)
            extra = ""
            if holdout:
                held = _report(drive, vision, target, gear, holdout)
                extra = f"  留出 ADE {held['ade']:.2f} m  FDE {held['fde']:.2f} m"
            print(
                f"驾驶 {step}/{steps}  训练 ADE {seen['ade']:.2f} m  FDE {seen['fde']:.2f} m{extra}",
                flush=True,
            )
            if seen["ade"] < best_ade - 1e-4:
                best_ade = seen["ade"]
                best_step = step
                stale = 0
                best_state = {key: value.detach().cpu().clone() for key, value in drive.state_dict().items()}
            else:
                stale += 20
            if best_ade < 0.3 and stale >= 80:
                break
    if not torch.equal(sentinel, picture.final.weight.detach().cpu()):
        raise RuntimeError("画面网络权重在驾驶训练里变了")
    drive.load_state_dict(best_state)
    return drive, best_step


def main():
    parser = argparse.ArgumentParser(description="Train the SanBengZi driving head")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--labels", type=str, default=str(ROOT / "outputs" / "drive_labels.pt"))
    parser.add_argument("--cache", type=str, default=str(ROOT / "outputs" / "cache_av2_s8_f4_256_street.pt"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = torch.load(args.labels, map_location="cpu", weights_only=False)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    vision = cache["vision"].float()
    target = labels["waypoints"].float()
    gear = labels["gear"].long()
    if vision.shape[0] != target.shape[0]:
        raise RuntimeError(f"特征 {vision.shape[0]} 段，路点 {target.shape[0]} 段，对不齐")
    baseline = _mean_baseline(target)
    picture = load_picture(device="cpu")
    picture_count = sum(param.numel() for param in picture.parameters())
    drive_count = sum(param.numel() for param in DrivePolicy().parameters())
    print(
        f"画面网络 {picture_count / 1e6:.2f} M 冻结  驾驶网络 {drive_count / 1e6:.2f} M  "
        f"宽 {HIDDEN}  层 {DEPTH}  头 {HEADS}",
        flush=True,
    )
    print(
        f"监督 {tuple(target.shape)}  平均训练路径在留出片段上 ADE {baseline['ade']:.2f} m  "
        f"FDE {baseline['fde']:.2f} m",
        flush=True,
    )
    print("先用 6 段拟合，后 2 段不参与更新", flush=True)
    probe, probe_step = train(picture, vision, target, gear, args.steps, args.lr, device, TRAIN, HOLDOUT)
    probe_train = _report(probe, vision, target, gear, TRAIN)
    probe_hold = _report(probe, vision, target, gear, HOLDOUT)
    print(
        f"留出检查采用第 {probe_step} 步  训练 ADE {probe_train['ade']:.2f} m  "
        f"留出 ADE {probe_hold['ade']:.2f} m  FDE {probe_hold['fde']:.2f} m",
        flush=True,
    )
    print("再用全部 8 段拟合，这是写进车端模型的驾驶头", flush=True)
    drive, best_step = train(picture, vision, target, gear, args.steps, args.lr, device, range(vision.shape[0]))
    fitted = _report(drive, vision, target, gear, range(vision.shape[0]))
    dest = ROOT / "outputs" / "sbzrv_drive.pt"
    torch.save(
        {
            "drive": {key: value.detach().cpu() for key, value in drive.state_dict().items()},
            "hidden": HIDDEN,
            "depth": DEPTH,
            "heads": HEADS,
            "picture": str(ROOT / "outputs" / "sbzrv.pt"),
            "picture_parameters": picture_count,
            "drive_parameters": drive_count,
            "navigation": False,
            "fit_index": list(range(vision.shape[0])),
            "best_step": best_step,
            "fit_ade_m": fitted["ade"],
            "fit_fde_m": fitted["fde"],
            "probe_train_index": list(TRAIN),
            "probe_holdout_index": list(HOLDOUT),
            "probe_step": probe_step,
            "probe_train_ade_m": probe_train["ade"],
            "probe_holdout_ade_m": probe_hold["ade"],
            "probe_holdout_fde_m": probe_hold["fde"],
            "baseline_holdout_ade_m": baseline["ade"],
            "baseline_holdout_fde_m": baseline["fde"],
            "logs": labels["logs"],
        },
        dest,
    )
    print(
        f"8 段拟合采用第 {best_step} 步  ADE {fitted['ade']:.2f} m  FDE {fitted['fde']:.2f} m  "
        f"挡位 {fitted['gear_correct']:.0%}",
        flush=True,
    )
    print(f"已保存 {dest}", flush=True)
    for index in range(vision.shape[0]):
        pred = fitted["waypoints"][index, -1]
        truth = target[index, -1]
        log = labels["logs"][index][:8]
        print(
            f"{log}  终点预测 x {float(pred[0]):.1f} y {float(pred[1]):.1f}  "
            f"真值 x {float(truth[0]):.1f} y {float(truth[1]):.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
