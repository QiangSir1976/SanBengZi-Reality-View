"""Sharpen a one-step sample with the seven camera photos.

The scene sample only sees an 8×8 token grid from each camera, so a fence bar
never reaches it and the one-step average stays soft. This stage reads that
sample together with the yaw and decides, for each area, which camera's pixels
paint it. The mix starts near zero, so an untrained stage leaves the sample as it is.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CameraPaint(nn.Module):
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Conv2d(3 + 21 + 2 + 8, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 7, 1),
        )

    def _yaw(self, yaw: torch.Tensor) -> torch.Tensor:
        freq = torch.arange(1, 5, device=yaw.device, dtype=yaw.dtype)
        angle = yaw[:, None] * freq[None]
        return torch.cat((angle.sin(), angle.cos()), dim=-1)

    def forward(self, soft: torch.Tensor, photos: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = soft.shape
        level = 128
        soft_s = F.interpolate(soft, size=(level, level), mode="bilinear", align_corners=False)
        cameras = photos.reshape(batch * 7, 3, height, width)
        cameras = F.interpolate(cameras, size=(level, level), mode="bilinear", align_corners=False)
        cameras = cameras.reshape(batch, 21, level, level)
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, level, device=soft.device),
            torch.linspace(-1.0, 1.0, level, device=soft.device),
            indexing="ij",
        )
        coord = torch.stack((xs, ys), 0)[None].expand(batch, -1, -1, -1)
        yaw_map = self._yaw(yaw)[:, :, None, None].expand(batch, -1, level, level)
        logits = self.net(torch.cat((soft_s, cameras, coord, yaw_map), 1))
        weight = torch.softmax(logits / self.temperature, dim=1)
        self.last_weight = weight
        weight = F.interpolate(weight, size=(height, width), mode="bilinear", align_corners=False)
        return (photos * weight[:, :, None]).sum(dim=1)
