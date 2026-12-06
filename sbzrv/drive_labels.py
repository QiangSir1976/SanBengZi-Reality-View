"""Future ego waypoints for the eight cached Argoverse 2 clips.

The street cache stores surround pictures and DINOv2 features. It does not
store the vehicle pose. Each log already on disk has a front-camera stamp
list; this module downloads only city_SE3_egovehicle.feather and turns the
pose after the last cached frame into eight ego-frame waypoints.

The ego frame matches the rest of this prototype: x forward, y left, origin
at the rear axle. That is also the Argoverse 2 ego frame. Waypoint spacing
is a design value, 0.5 s, not a Tesla output rate.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .av2 import BUCKET, PREFIX, ROOT, _column, _get, _quiet_table, _rotation, _stamps, _times, scene_ids
from .drive_policy import WAYPOINT_DT, WAYPOINTS


def _pose_table(log: str):
    dest = ROOT / "data" / "av2" / log / "city_SE3_egovehicle.feather"
    _get(BUCKET + PREFIX + log + "/city_SE3_egovehicle.feather", dest)
    table = _quiet_table(dest)
    times = _column(table, "timestamp_ns").astype(np.int64)
    trans = np.stack([_column(table, key).astype(np.float64) for key in ("tx_m", "ty_m", "tz_m")], axis=1)
    quats = np.stack([_column(table, key).astype(np.float64) for key in ("qw", "qx", "qy", "qz")], axis=1)
    order = np.argsort(times, kind="mergesort")
    times, trans, quats = times[order], trans[order], quats[order]
    _, unique = np.unique(times, return_index=True)
    return times[unique], trans[unique], quats[unique]


def _nearest(times: np.ndarray, stamp: int) -> int:
    position = int(np.searchsorted(times, stamp))
    choices = [index for index in (position - 1, position) if 0 <= index < len(times)]
    picked = min(choices, key=lambda index: abs(int(times[index]) - stamp))
    gap_ms = abs(int(times[picked]) - stamp) / 1e6
    if gap_ms > 50:
        raise RuntimeError(f"位姿和画面相差 {gap_ms:.0f} ms")
    return picked


def _translation_at(times: np.ndarray, trans: np.ndarray, stamp: int) -> np.ndarray:
    if stamp < int(times[0]) or stamp > int(times[-1]):
        raise RuntimeError("未来路点超出了这段日志的位姿")
    position = int(np.searchsorted(times, stamp))
    if position == 0 or int(times[position]) == stamp:
        return trans[min(position, len(times) - 1)]
    left, right = position - 1, position
    span = int(times[right]) - int(times[left])
    alpha = (stamp - int(times[left])) / span
    return (1.0 - alpha) * trans[left] + alpha * trans[right]


def waypoints_for_log(log: str, frames: int) -> tuple[torch.Tensor, int, int]:
    """Return (WAYPOINTS, 2) meters in the last frame's ego frame, plus gear and the decision time."""
    times, trans, quats = _pose_table(log)
    frame_stamps = _times(_stamps(log, "front"), frames)
    now_ns = int(frame_stamps[-1])
    now = _nearest(times, now_ns)
    rotation = _rotation(*(float(value) for value in quats[now]))
    origin = trans[now]
    points = []
    for step in range(1, WAYPOINTS + 1):
        future = _translation_at(times, trans, now_ns + int(round(step * WAYPOINT_DT * 1e9)))
        ego = rotation.T @ (future - origin)
        points.append((float(ego[0]), float(ego[1])))
    path = torch.tensor(points, dtype=torch.float32)
    gear = 1 if float(path[0, 0]) < -0.2 else 0
    return path, gear, now_ns


def build(frames: int = 4) -> dict:
    logs = scene_ids(8)
    paths, gears, now = [], [], []
    gaps = []
    for log in logs:
        stamps = _times(_stamps(log, "front"), frames)
        gaps.append((int(stamps[-1]) - int(stamps[0])) / 1e9)
        path, gear, now_ns = waypoints_for_log(log, frames)
        paths.append(path)
        gears.append(gear)
        now.append(now_ns)
        end = path[-1]
        print(
            f"{log[:8]}  四帧跨度 {gaps[-1]:.2f} s  4 秒终点 x {float(end[0]):6.1f} m  y {float(end[1]):6.1f} m  "
            f"挡位 {'倒车' if gear else '前进'}",
            flush=True,
        )
    return {
        "waypoints": torch.stack(paths, 0),
        "gear": torch.tensor(gears, dtype=torch.long),
        "logs": logs,
        "now_ns": torch.tensor(now, dtype=torch.int64),
        "frame_span_s": torch.tensor(gaps, dtype=torch.float32),
        "dt": WAYPOINT_DT,
        "waypoints_per_path": WAYPOINTS,
    }


def main():
    parser = argparse.ArgumentParser(description="Build ego-frame waypoints from Argoverse 2 pose")
    parser.add_argument("--frames", type=int, default=4)
    args = parser.parse_args()
    labels = build(args.frames)
    dest = ROOT / "outputs" / "drive_labels.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(labels, dest)
    print(f"已写入 {dest}", flush=True)


if __name__ == "__main__":
    main()
