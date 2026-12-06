"""Laptop driving head on the public driving-network interface.

Tesla's published contract is a recent vision-feature sequence in, and
driving actions out. Navigation is a product input; Tesla has not published
how a route enters the 3-billion-parameter network. The split below is a
design for this laptop: the polyline is geometry, maneuver prompts are
decisions at forks, and a point of interest moves the path only when it is
the chosen stop.

Widths, horizon, and wheelbase are design values, not Tesla's layer table.
Generated pixels never enter this module. The path is in vehicle meters:
x forward, y left, origin at the rear axle. Heading zero points north,
and positive heading turns toward east.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import ROOT


# Design values. Not a Tesla layer table.
HIDDEN = 256
DEPTH = 4
HEADS = 4
WAYPOINTS = 8
WAYPOINT_DT = 0.5
WHEELBASE = 2.8
PER_CAMERA = 64
VISION_DIM = 768
ROUTE_POINTS = 16
ROUTE_HORIZON = 400.0
METRIC_SCALE = 100.0
LAT_METERS = 111_132.0
LON_METERS = 111_320.0

MANEUVERS = (
    "直行", "左转", "右转", "掉头",
    "驶入匝道", "驶出匝道", "上高架", "下高架",
    "汇入", "岔路",
)
POIS = ("加油站", "超市", "酒店", "饭店", "其他")


@dataclass
class Navigation:
    """One planned route, already aligned across the batch.

    Lon/lat are degrees, longitude first. Masks are true where a slot is real.
    poi_selected marks a stop the driver asked for. Other points of interest
    stay in the context and are not targets.
    """

    route_lonlat: torch.Tensor
    ego_lonlat: torch.Tensor
    ego_heading: torch.Tensor
    maneuver_kind: torch.Tensor
    maneuver_lonlat: torch.Tensor
    maneuver_mask: torch.Tensor
    poi_kind: torch.Tensor
    poi_lonlat: torch.Tensor
    poi_selected: torch.Tensor
    poi_mask: torch.Tensor


@dataclass
class DriveOutput:
    waypoints: torch.Tensor
    gear_logits: torch.Tensor


def lonlat_to_ego(lonlat: torch.Tensor, ego_lonlat: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """Map (..., 2) lon/lat into the ego frame of each batch row."""
    extra = lonlat.dim() - 2
    view = (ego_lonlat.shape[0],) + (1,) * extra
    lon0 = ego_lonlat[:, 0].view(view)
    lat0 = ego_lonlat[:, 1].view(view)
    east = (lonlat[..., 0] - lon0) * LON_METERS * torch.cos(lat0 * math.pi / 180.0)
    north = (lonlat[..., 1] - lat0) * LAT_METERS
    yaw = heading.view(view)
    forward = east * torch.sin(yaw) + north * torch.cos(yaw)
    left = -east * torch.cos(yaw) + north * torch.sin(yaw)
    return torch.stack((forward, left), dim=-1)


def _resample(points: torch.Tensor, count: int, horizon: float) -> torch.Tensor:
    """Even samples along the polyline, starting at the point nearest the car."""
    if points.shape[0] == 1:
        return points.expand(count, -1).clone()
    segment = points[1:] - points[:-1]
    length = segment.norm(dim=-1).clamp_min(1e-6)
    ratio = ((-points[:-1]) * segment).sum(-1) / length.square()
    ratio = ratio.clamp(0, 1)
    projected = points[:-1] + ratio[:, None] * segment
    chosen = int(projected.norm(dim=-1).argmin())
    rest = torch.cat((projected[chosen:chosen + 1], points[chosen + 1:]), dim=0)
    step = (rest[1:] - rest[:-1]).norm(dim=-1)
    cumulative = torch.cat((rest.new_zeros(1), step.cumsum(0)))
    total = float(cumulative[-1])
    if total < 1e-4:
        return rest[:1].expand(count, -1).clone()
    reach = min(horizon, total)
    samples = torch.linspace(0, reach, count, device=points.device, dtype=points.dtype)
    index = torch.searchsorted(cumulative, samples).clamp(1, rest.shape[0] - 1)
    span = (cumulative[index] - cumulative[index - 1]).clamp_min(1e-6)
    mix = ((samples - cumulative[index - 1]) / span).unsqueeze(-1)
    return rest[index - 1] * (1 - mix) + rest[index] * mix


class DrivePolicy(nn.Module):
    """Pool each camera, then predict a path and a gear.

    Navigation tokens are optional. The on-vehicle model trains and runs
    without them: the same vision sequence is the only input.
    """

    def __init__(self, hidden: int = HIDDEN, depth: int = DEPTH, heads: int = HEADS):
        super().__init__()
        self.hidden = hidden
        self.project = nn.Linear(VISION_DIM, hidden)
        self.camera = nn.Embedding(8, hidden)
        self.time = nn.Embedding(8, hidden)
        self.query = nn.Parameter(torch.zeros(1, 1, hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.path = nn.Linear(hidden, WAYPOINTS * 2)
        self.gear = nn.Linear(hidden, 2)
        self.route = nn.Linear(2, hidden)
        self.maneuver = nn.Embedding(len(MANEUVERS), hidden)
        self.maneuver_where = nn.Linear(3, hidden)
        self.poi = nn.Embedding(len(POIS), hidden)
        self.poi_role = nn.Embedding(2, hidden)
        self.poi_where = nn.Linear(2, hidden)
        self.route_kind = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.zeros_(self.path.weight)
        nn.init.zeros_(self.path.bias)
        nn.init.zeros_(self.gear.weight)
        nn.init.zeros_(self.gear.bias)
        nn.init.normal_(self.query, std=0.02)

    def _navigation(self, nav: Navigation) -> tuple[torch.Tensor, torch.Tensor]:
        batch = nav.route_lonlat.shape[0]
        route_rows = []
        for index in range(batch):
            ego_route = lonlat_to_ego(
                nav.route_lonlat[index:index + 1],
                nav.ego_lonlat[index:index + 1],
                nav.ego_heading[index:index + 1],
            )[0]
            route_rows.append(_resample(ego_route, ROUTE_POINTS, ROUTE_HORIZON))
        route = torch.stack(route_rows, 0)
        route_tokens = self.route(route / METRIC_SCALE) + self.route_kind

        maneuver_xy = lonlat_to_ego(nav.maneuver_lonlat, nav.ego_lonlat, nav.ego_heading)
        distance = maneuver_xy.norm(dim=-1, keepdim=True)
        maneuver_tokens = (
            self.maneuver(nav.maneuver_kind.clamp(0, len(MANEUVERS) - 1))
            + self.maneuver_where(torch.cat((maneuver_xy, distance), dim=-1) / METRIC_SCALE)
        )
        keep_maneuver = nav.maneuver_mask & (distance.squeeze(-1) <= ROUTE_HORIZON)

        poi_xy = lonlat_to_ego(nav.poi_lonlat, nav.ego_lonlat, nav.ego_heading)
        poi_tokens = (
            self.poi(nav.poi_kind.clamp(0, len(POIS) - 1))
            + self.poi_role(nav.poi_selected.long())
            + self.poi_where(poi_xy / METRIC_SCALE)
        )
        poi_distance = poi_xy.norm(dim=-1)
        keep_poi = nav.poi_mask & (nav.poi_selected | (poi_distance <= ROUTE_HORIZON))

        tokens = torch.cat((route_tokens, maneuver_tokens, poi_tokens), dim=1)
        route_keep = torch.ones(batch, ROUTE_POINTS, dtype=torch.bool, device=route.device)
        keep = torch.cat((route_keep, keep_maneuver, keep_poi), dim=1)
        return tokens, ~keep

    def forward(self, vision: torch.Tensor, nav: Navigation | None = None) -> DriveOutput:
        """vision is (B, T, cameras * 64, 768)."""
        batch, frames, tokens, dim = vision.shape
        if dim != VISION_DIM or tokens % PER_CAMERA != 0:
            raise RuntimeError(f"需要每相机 {PER_CAMERA} 个 {VISION_DIM} 维特征，得到 {tuple(vision.shape)}")
        cameras = tokens // PER_CAMERA
        if cameras > self.camera.num_embeddings or frames > self.time.num_embeddings:
            raise RuntimeError(f"相机 {cameras} 或帧数 {frames} 超出嵌入表")
        pooled = vision.reshape(batch, frames, cameras, PER_CAMERA, dim).mean(dim=3)
        seen = self.project(pooled)
        cam_index = torch.arange(cameras, device=vision.device)
        time_index = torch.arange(frames, device=vision.device)
        seen = seen + self.camera(cam_index).view(1, 1, cameras, -1)
        seen = seen + self.time(time_index).view(1, frames, 1, -1)
        sequence = seen.reshape(batch, frames * cameras, self.hidden)
        padding = None
        if nav is not None:
            nav_tokens, nav_padding = self._navigation(nav)
            sequence = torch.cat((nav_tokens, sequence), dim=1)
            padding = torch.cat((
                nav_padding,
                torch.zeros(batch, sequence.shape[1] - nav_padding.shape[1], dtype=torch.bool, device=vision.device),
            ), dim=1)
        query = self.query.expand(batch, -1, -1)
        sequence = torch.cat((query, sequence), dim=1)
        if padding is not None:
            padding = torch.cat((
                torch.zeros(batch, 1, dtype=torch.bool, device=vision.device),
                padding,
            ), dim=1)
        hidden = self.norm(self.blocks(sequence, src_key_padding_mask=padding)[:, 0])
        waypoints = self.path(hidden).view(batch, WAYPOINTS, 2)
        return DriveOutput(waypoints=waypoints, gear_logits=self.gear(hidden))


def controls_from_waypoints(waypoints: torch.Tensor, dt: float = WAYPOINT_DT, wheelbase: float = WHEELBASE):
    """Read speed and steer from the first step. Deterministic, not a learned head.

    wheelbase is a design value in meters. Heading zero points along +x.
    """
    step = waypoints[:, 0]
    distance = step.norm(dim=-1).clamp_min(1e-6)
    speed = distance / dt
    heading = torch.atan2(step[:, 1], step[:, 0])
    steer = torch.atan(wheelbase * torch.sin(heading) / distance)
    return speed, steer


def _sample_navigation() -> Navigation:
    """A short route facing north, with one right turn and two points of interest."""
    lat = 31.2304
    lon = 121.4737
    north = 100.0 / LAT_METERS
    east = 50.0 / (LON_METERS * math.cos(lat * math.pi / 180.0))
    route = torch.tensor([[
        [lon, lat],
        [lon, lat + north],
        [lon + east, lat + north],
    ]], dtype=torch.float32)
    return Navigation(
        route_lonlat=route,
        ego_lonlat=torch.tensor([[lon, lat]], dtype=torch.float32),
        ego_heading=torch.zeros(1),
        maneuver_kind=torch.tensor([[2]]),
        maneuver_lonlat=torch.tensor([[[lon, lat + north]]], dtype=torch.float32),
        maneuver_mask=torch.tensor([[True]]),
        poi_kind=torch.tensor([[0, 2]]),
        poi_lonlat=torch.tensor([[
            [lon - east, lat + 0.3 * north],
            [lon + east, lat + north],
        ]], dtype=torch.float32),
        poi_selected=torch.tensor([[False, True]]),
        poi_mask=torch.tensor([[True, True]]),
    )


def main():
    parser = argparse.ArgumentParser(description="Run the laptop driving head on one cached clip")
    parser.add_argument("--cache", type=str, default=str(ROOT / "outputs" / "cache_av2_s8_f4_256_street.pt"))
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    vision = cache["vision"][:1]
    nav = _sample_navigation()
    ahead = lonlat_to_ego(nav.route_lonlat[:, 1], nav.ego_lonlat, nav.ego_heading)
    policy = DrivePolicy().eval()
    with torch.no_grad():
        out = policy(vision, nav)
        speed, steer = controls_from_waypoints(out.waypoints)
    print(
        f"特征 {tuple(vision.shape)}  路径 {tuple(out.waypoints.shape)}  "
        f"挡位 {tuple(out.gear_logits.shape)}  未训练速度 {float(speed):.3f} m/s",
        flush=True,
    )
    print(
        f"正北 100 m 落到车体坐标 x {float(ahead[0, 0]):.1f} m  y {float(ahead[0, 1]):.1f} m",
        flush=True,
    )
    print(
        f"导航 token：折线 {ROUTE_POINTS}  引导 {int(nav.maneuver_mask.sum())}  "
        f"兴趣点 {int(nav.poi_mask.sum())}，其中选定停靠 {int(nav.poi_selected.sum())}",
        flush=True,
    )
    print("缓存里没有自车位姿，这一步只检查接口，没有计算驾驶损失。", flush=True)


if __name__ == "__main__":
    main()
