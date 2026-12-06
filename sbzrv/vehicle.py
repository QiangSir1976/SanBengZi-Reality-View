"""On-vehicle fork for this laptop prototype.

Public contract, from the 2026-11-22 description of the car stack: one recent
vision-feature sequence feeds a driving network that emits actions, and the
same features feed a separate picture network. Rendered pixels do not re-enter
the driving network. Gear is a second driving output.

What is a design value here, not that published stack: DINOv2 features stand
in for the shared encoder, the picture network is the existing 31.6 M
MeanFlow, and the driving network is the small path head. Navigation is not
an input. Widths are not the unpublished 3-billion-parameter layer table.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ROOT, Config
from .drive_policy import DrivePolicy, HIDDEN, DEPTH, HEADS
from .model import VideoMeanFlow, load_weights


class SanBengZi(nn.Module):
    """Picture network and driving network on one vision sequence."""

    def __init__(self, picture: VideoMeanFlow, drive: DrivePolicy):
        super().__init__()
        self.picture = picture
        self.drive = drive
        self.picture.eval()
        for param in self.picture.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.picture.eval()
        return self

    def actions(self, vision: torch.Tensor):
        """Waypoints and gear logits. The picture tensor is not read."""
        return self.drive(vision)

    def velocity(self, z, t, r, vision, view_id):
        """MeanFlow velocity. Driving actions are not an input."""
        return self.picture(z, t, r, vision, view_id)


def load_picture(path=None, device: str | torch.device = "cpu") -> VideoMeanFlow:
    path = ROOT / "outputs" / "sbzrv.pt" if path is None else path
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    picture = VideoMeanFlow(
        hidden=cfg.hidden,
        depth=cfg.depth,
        heads=cfg.heads,
        frames=cfg.frames,
        latent_channels=cfg.latent_channels,
        latent_size=cfg.latent_size,
        tubelet=cfg.tubelet,
        vision_dim=cfg.vision_dim,
    )
    load_weights(picture, ckpt["model"])
    picture.to(device)
    picture.eval()
    for param in picture.parameters():
        param.requires_grad_(False)
    return picture


def load_drive(path=None, device: str | torch.device = "cpu") -> DrivePolicy:
    path = ROOT / "outputs" / "sbzrv_drive.pt" if path is None else path
    blob = torch.load(path, map_location="cpu", weights_only=False)
    drive = DrivePolicy(int(blob.get("hidden", HIDDEN)), int(blob.get("depth", DEPTH)), int(blob.get("heads", HEADS)))
    drive.load_state_dict(blob["drive"])
    drive.to(device)
    drive.eval()
    return drive


def load_vehicle(picture_path=None, drive_path=None, device: str | torch.device = "cpu") -> SanBengZi:
    return SanBengZi(load_picture(picture_path, device), load_drive(drive_path, device))
