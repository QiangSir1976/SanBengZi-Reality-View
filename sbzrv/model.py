"""Video transformer trained as a conditional MeanFlow.

One block applies AdaLN, then spatial attention, temporal attention and
cross-attention to the frozen vision tokens, then a second AdaLN and an MLP.
Time and the two camera rigs enter through AdaLN. Vision tokens are a
cross-attention condition with tangent zero.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _sincos_1d(n: int, dim: int) -> torch.Tensor:
    omega = torch.arange(dim // 2, dtype=torch.float32) / (dim // 2)
    omega = 1.0 / (10000 ** omega)
    pos = torch.arange(n, dtype=torch.float32)[:, None] * omega[None]
    return torch.cat((pos.sin(), pos.cos()), dim=1)


def _sincos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    half = dim // 2
    y = _sincos_1d(h, half)
    x = _sincos_1d(w, half)
    yy = y[:, None, :].expand(h, w, half)
    xx = x[None, :, :].expand(h, w, half)
    return torch.cat((yy, xx), dim=-1).reshape(h * w, dim)


def timestep_embedding(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    half = dim // 2
    cached = getattr(timestep_embedding, "_freqs", None)
    if cached is None or cached.device != t.device or cached.shape[0] != half:
        cached = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        timestep_embedding._freqs = cached
    args = t.float()[:, None] * cached[None]
    return torch.cat((args.cos(), args.sin()), dim=-1)


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, _ = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = _attend(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.proj(out)


def _jvp_active() -> bool:
    """MeanFlow's du/dt uses forward-mode AD. The fused attention kernel cannot."""
    functorch = getattr(torch._C, "_functorch", None)
    peek = getattr(functorch, "peek_interpreter_stack", None) if functorch else None
    if peek is None:
        return False
    return peek() is not None


def _attend_near(attn, flat, near, bias=None):
    """Each query attends its own nine facing cells. The cell mean stays in the values."""
    bt, tokens, dim = flat.shape
    heads = attn.heads
    head_dim = attn.head_dim
    query = attn.q(flat).reshape(bt, tokens, heads, head_dim).permute(0, 2, 1, 3)
    kv = attn.kv(near).reshape(bt, tokens, 9, 2, heads, head_dim)
    key = kv[:, :, :, 0].permute(0, 3, 1, 2, 4)
    value = kv[:, :, :, 1].permute(0, 3, 1, 2, 4)
    scores = (query.unsqueeze(3) * key).sum(-1) * (head_dim ** -0.5)
    if bias is not None:
        scores = scores + bias.to(device=scores.device, dtype=scores.dtype).view(1, 1, 1, 9)
    weight = torch.softmax(scores.float(), dim=-1).to(dtype=value.dtype)
    mixed = (weight.unsqueeze(-1) * value).sum(3)
    mixed = mixed.permute(0, 2, 1, 3).reshape(bt, tokens, dim)
    return attn.proj(mixed)


def _attend(q, k, v):
    """Short sequences stay on the explicit map.

    The 4096-token map uses the fused kernel. Forward-mode AD, which MeanFlow
    uses for du/dt, is not implemented for that kernel, so the JVP falls back
    to a query chunk of ordinary matmul.
    """
    n = q.shape[-2]
    scale = q.shape[-1] ** -0.5
    if n < 2048:
        attn = (q * scale) @ k.transpose(-2, -1)
        return attn.softmax(dim=-1) @ v
    if _jvp_active():
        parts = []
        for start in range(0, n, 256):
            score = (q[..., start:start + 256, :] * scale) @ k.transpose(-2, -1)
            parts.append(score.softmax(dim=-1) @ v)
        return torch.cat(parts, dim=-2)
    return F.scaled_dot_product_attention(q, k, v)


class _CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context):
        b, n, _ = x.shape
        q = self.q(x).reshape(b, n, self.heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(context).reshape(b, context.shape[1], 2, self.heads, self.head_dim)
        k, v = kv[:, :, 0].permute(0, 2, 1, 3), kv[:, :, 1].permute(0, 2, 1, 3)
        if _jvp_active():
            attn = (q * (self.head_dim ** -0.5)) @ k.transpose(-2, -1)
            out = attn.softmax(dim=-1) @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, -1))


class _GradKeys(nn.Module):
    """Pack the 128-grid luminance gradient into keys. Nothing is added to the velocity."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.normal_(self.proj[0].weight, std=0.02)
        nn.init.zeros_(self.proj[0].bias)
        nn.init.normal_(self.proj[2].weight, std=0.02)
        nn.init.zeros_(self.proj[2].bias)
        self.sign = nn.Linear(8, dim, bias=False)
        nn.init.zeros_(self.sign.weight)
        self.sign_gain = nn.Parameter(torch.tensor(8.0))
        self.register_buffer("pos", _sincos_2d(64, 64, dim), persistent=False)

    def forward(self, edges: torch.Tensor) -> torch.Tensor:
        if edges.dim() == 5:
            edges = edges[:, 0]
        if edges.dim() == 3:
            edges = edges.unsqueeze(0)
        if edges.shape[-1] != 128 or edges.shape[-2] != 128:
            edges = F.interpolate(edges.float(), size=(128, 128), mode="bilinear", align_corners=False)
        cells = edges.unfold(2, 2, 2).unfold(3, 2, 2)
        cells = cells.permute(0, 2, 3, 1, 4, 5).reshape(edges.shape[0], 64 * 64, 8)
        cells = cells.to(dtype=self.proj[0].weight.dtype)
        hidden = self.proj(cells) + self.sign_gain.clamp(0.0, 12.0) * self.sign(cells)
        return hidden + self.pos.to(device=hidden.device, dtype=hidden.dtype)


def _neighbor_keys(keys: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """Gather the gradient keys in a square around each token. Same grid, same order."""
    batch, count, dim = keys.shape
    side = int(math.isqrt(count))
    span = radius * 2 + 1
    field = keys.view(batch, side, side, dim).permute(0, 3, 1, 2)
    field = F.pad(field, (radius, radius, radius, radius))
    patches = field.unfold(2, span, 1).unfold(3, span, 1)
    return patches.permute(0, 2, 3, 4, 5, 1).reshape(batch, count, span * span, dim)


def _local_cross(attn: _CrossAttention, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Cross-attention with a different few keys at every token."""
    batch, count, dim = query.shape
    near = keys.shape[2]
    q = attn.q(query).reshape(batch, count, attn.heads, attn.head_dim).permute(0, 2, 1, 3)
    kv = attn.kv(keys.reshape(batch * count, near, dim))
    kv = kv.reshape(batch, count, near, 2, attn.heads, attn.head_dim)
    key = kv[:, :, :, 0].permute(0, 3, 1, 2, 4)
    value = kv[:, :, :, 1].permute(0, 3, 1, 2, 4)
    score = (q.unsqueeze(3) * (attn.head_dim ** -0.5) * key).sum(-1)
    center = torch.zeros(near, device=score.device, dtype=score.dtype)
    center[near // 2] = 2.0
    weight = (score + center).softmax(dim=-1)
    mixed = (weight.unsqueeze(-1) * value).sum(3)
    return attn.proj(mixed.permute(0, 2, 1, 3).reshape(batch, count, dim))


class _MLP(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class ShortWindowFusion(nn.Module):
    """Lite SanBengZi.md §2.3 short-window temporal mixer on camera tokens.

    Input is B,T,N,D (T nearby camera timestamps). Output is B,1,N,D so the
    MeanFlow cross-attn still sees one unified condition tensor C.
    """

    def __init__(self, dim: int, layers: int = 2, heads: int = 4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.time_embed = nn.Parameter(torch.zeros(1, 16, 1, dim))
        nn.init.normal_(self.time_embed, std=0.02)

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        # vision: B,T,N,D
        batch, steps, count, dim = vision.shape
        if steps == 1:
            return vision
        stamp = self.time_embed[:, :steps].to(dtype=vision.dtype)
        tokens = (vision + stamp).permute(0, 2, 1, 3).reshape(batch * count, steps, dim)
        mixed = self.encoder(tokens)
        # Prefer the newest timestamp (last) after temporal mixing.
        latest = mixed[:, -1, :].reshape(batch, count, dim)
        return latest[:, None]


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.spatial = _SelfAttention(dim, heads)
        self.temporal = _SelfAttention(dim, heads)
        self.cross = _CrossAttention(dim, heads)
        self.cross_grad = _CrossAttention(dim, heads)
        nn.init.zeros_(self.cross_grad.proj.weight)
        nn.init.zeros_(self.cross_grad.proj.bias)
        self.grad_scale = nn.Parameter(torch.tensor(0.1))
        self.cross_geo = _CrossAttention(dim, heads)
        nn.init.zeros_(self.cross_geo.proj.weight)
        nn.init.zeros_(self.cross_geo.proj.bias)
        self.geo_scale = nn.Parameter(torch.tensor(0.1))
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = _MLP(dim, mlp_ratio)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        self.camera = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, cond, vision, vision_fine=None, detail=None, near=None):
        b, t, s, d = x.shape
        g1, b1, a1, g2, b2, a2 = self.ada(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + g1[:, None, None, :]) + b1[:, None, None, :]
        h = self.spatial(h.reshape(b * t, s, d)).reshape(b, t, s, d)
        h = h.permute(0, 2, 1, 3).reshape(b * s, t, d)
        h = self.temporal(h).reshape(b, s, t, d).permute(0, 2, 1, 3)
        flat = h.reshape(b * t, s, d)
        vis = vision.reshape(b * t, vision.shape[2], d)
        h = self.cross(flat, vis)
        local = None
        geo = None
        if vision_fine is not None:
            src = vision_fine.reshape(b * t, vision_fine.shape[-2], d)
            # Geometrically lifted keys sit on the same token grid. A 3×3
            # neighborhood lets each cell read the aligned cameras beside it.
            if src.shape[1] == s:
                geo = _local_cross(self.cross_geo, flat, _neighbor_keys(src, radius=1))
            else:
                local = _local_cross(self.cross_grad, flat, _neighbor_keys(src, radius=0))
        if detail is not None:
            grad = detail.reshape(b * t, detail.shape[-2], d)
            local = _local_cross(self.cross_grad, flat, _neighbor_keys(grad, radius=0))
        h = h.reshape(b, t, s, d)
        x = x + (a1 + self.camera)[:, None, None, :] * h
        if geo is not None:
            x = x + self.geo_scale.clamp(0.0, 1.0) * geo.reshape(b, t, s, d)
        if local is not None:
            x = x + self.grad_scale.clamp(0.0, 1.0) * local.reshape(b, t, s, d)
        h = self.norm2(x) * (1 + g2[:, None, None, :]) + b2[:, None, None, :]
        return x + a2[:, None, None, :] * self.mlp(h), None


class RayGather(nn.Module):
    """Reads a 4×4 cell from the camera that faces the same way.

    The match is a direction inside the generator. The last layer starts at
    zero, so an untrained gather leaves the sample unchanged.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.value = nn.Linear(48, dim)
        nn.init.normal_(self.value.weight, std=0.02)
        nn.init.zeros_(self.value.bias)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.logit = nn.Parameter(torch.tensor(6.0))

    def forward(self, photos: torch.Tensor, query_rays: torch.Tensor, key_rays: torch.Tensor) -> torch.Tensor:
        batch, cameras, channels, _, _ = photos.shape
        cells = photos.unfold(3, 4, 4).unfold(4, 4, 4)
        cells = cells.permute(0, 1, 3, 4, 2, 5, 6).reshape(batch, cameras * 64 * 64, channels * 16)
        value = self.value(cells)
        dots = torch.einsum("bsd,bkd->bsk", query_rays, key_rays)
        weight = torch.softmax(self.logit * dots, dim=-1)
        gathered = torch.einsum("bsk,bkd->bsd", weight, value)
        return self.out(gathered)[:, None]


class _RayEmbed(nn.Module):
    """Turns a direction into a feature. The last layer starts at zero."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, directions: torch.Tensor) -> torch.Tensor:
        return self.net(directions)


class SceneNet(nn.Module):
    """One virtual camera from seven letterboxed views.

    Each output cell reads the encoded neighborhood that faces the same way,
    including the ground plane. Several convolutions then synthesize the
    picture. The last layer starts at zero, so the picture starts gray.
    """

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
        )
        self.temp = nn.Parameter(torch.tensor(2.5))
        self.ground_temp = nn.Parameter(torch.tensor(3.0))
        self.mix = nn.Sequential(
            nn.Conv2d(99, 96, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 96, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv2d(96, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 3, 3, padding=1),
        )
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def _blend(self, sampled, score, valid, temp):
        temp = temp.clamp(1.0, 8.0)
        logits = temp * score
        logits = logits.masked_fill(valid < 0.5, -1.0e4)
        weight = torch.softmax(logits, dim=1)
        none = valid.sum(dim=1, keepdim=True) < 0.5
        weight = torch.where(none, torch.zeros_like(weight), weight)
        fused = (weight[:, :, None] * sampled).sum(dim=1)
        conf = weight.amax(dim=1)
        conf = torch.where(none[:, 0], torch.zeros_like(conf), conf)
        return fused, conf[:, None]

    def forward(self, photos: torch.Tensor, proj) -> torch.Tensor:
        batch, cameras, _channels, height, width = photos.shape
        feat = self.enc(photos.reshape(batch * cameras, _channels, height, width))
        channels = feat.shape[1]
        feat = feat.reshape(batch, cameras, channels, height, width)
        dir_grid, dir_score, dir_valid, ground_grid, ground_score, ground_valid, aim = proj
        pooled = feat.reshape(batch * cameras, channels, height, width)
        direction = F.grid_sample(
            pooled, dir_grid.reshape(batch * cameras, height, width, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        ).reshape(batch, cameras, channels, height, width)
        ground = F.grid_sample(
            pooled, ground_grid.reshape(batch * cameras, height, width, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        ).reshape(batch, cameras, channels, height, width)
        seen, dir_conf = self._blend(direction, dir_score, dir_valid, self.temp.clamp(max=4.0))
        floor, ground_conf = self._blend(ground, ground_score, ground_valid, self.ground_temp)
        context = feat[:, 0].mean(dim=(-2, -1))[:, :, None, None].expand(-1, -1, height, width)
        fused = torch.cat((seen, floor, dir_conf, ground_conf, aim[:, None], context), dim=1)
        return torch.sigmoid(self.mix(fused))


class RayCond(nn.Module):
    """Per-token appearance for the mean-flow blocks.

    Each latent cell receives the encoded neighborhood facing the same way,
    including the ground. The blocks still predict the velocity.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 48, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 48, 4, stride=2, padding=1),
            nn.GELU(),
        )
        self.temp = nn.Parameter(torch.tensor(2.5))
        self.ground_temp = nn.Parameter(torch.tensor(3.0))
        self.proj = nn.Linear(99, dim)
        self.color = nn.Linear(6, dim)
        self.scale = nn.Parameter(torch.tensor(4.0))
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.color.weight, std=0.05)
        nn.init.zeros_(self.color.bias)

    def _blend(self, sampled, score, valid, temp):
        sampled = torch.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0)
        logits = temp.clamp(1.0, 6.0) * torch.nan_to_num(score, nan=0.0)
        logits = logits.masked_fill(valid < 0.5, -1.0e4)
        weight = torch.softmax(logits, dim=1)
        none = valid.sum(dim=1, keepdim=True) < 0.5
        weight = torch.where(none, torch.zeros_like(weight), weight)
        fused = (weight[:, :, None] * sampled).sum(dim=1)
        conf = weight.amax(dim=1)
        conf = torch.where(none[:, 0], torch.zeros_like(conf), conf)
        return fused, conf[:, None]

    def _sample(self, feat: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        batch, cameras, channels, _height, _width = feat.shape
        gh, gw = grid.shape[-3], grid.shape[-2]
        grid = torch.nan_to_num(grid, nan=0.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0)
        flat = feat.reshape(batch * cameras, channels, feat.shape[-2], feat.shape[-1])
        sampled = F.grid_sample(
            flat, grid.reshape(batch * cameras, gh, gw, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        )
        return sampled.reshape(batch, cameras, channels, gh, gw)

    def forward(self, photos: torch.Tensor, proj, side: int) -> torch.Tensor:
        batch, cameras, channels, height, width = photos.shape
        feat = self.enc(photos.reshape(batch * cameras, channels, height, width))
        feat = feat.reshape(batch, cameras, feat.shape[1], feat.shape[2], feat.shape[3])
        dir_grid, dir_score, dir_valid, ground_grid, ground_score, ground_valid, aim = proj
        direction, dir_conf = self._blend(self._sample(feat, dir_grid), dir_score, dir_valid, self.temp)
        ground, ground_conf = self._blend(self._sample(feat, ground_grid), ground_score, ground_valid, self.ground_temp)
        rgb_dir, _ = self._blend(self._sample(photos, dir_grid), dir_score, dir_valid, self.temp)
        rgb_ground, _ = self._blend(self._sample(photos, ground_grid), ground_score, ground_valid, self.ground_temp)
        aim = aim[:, None]
        if aim.shape[-2:] != direction.shape[-2:]:
            aim = F.interpolate(aim, size=direction.shape[-2:], mode="bilinear", align_corners=True)
        fused = torch.cat((direction, ground, dir_conf, ground_conf, aim), dim=1)
        if fused.shape[-1] != side or fused.shape[-2] != side:
            fused = F.interpolate(fused, size=(side, side), mode="bilinear", align_corners=True)
        fused = fused.flatten(2).transpose(1, 2).contiguous()
        color = torch.cat((rgb_dir, rgb_ground), dim=1)
        if color.shape[-2] != side or color.shape[-1] != side:
            color = F.interpolate(color, size=(side, side), mode="bilinear", align_corners=True)
        color = color.flatten(2).transpose(1, 2).contiguous()
        return self.color(color)


class LocalLatent(nn.Module):
    """One latent per view, read from the camera color at that pixel.

    A few convolutions see the cell and its neighbors. Their output is the
    clean latent inside the velocity, so one step returns that latent.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.temp = nn.Parameter(torch.tensor(2.5))
        self.ground_temp = nn.Parameter(torch.tensor(3.0))
        self.pack = nn.PixelUnshuffle(2)
        self.net = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, channels, 1),
        )
        # 512 camera squares pack each 4×4 cell into channels. The latent grid
        # stays 128, so the convolution does not downsample the edges again.
        self.pack_fine = nn.PixelUnshuffle(4)
        self.fine = nn.Sequential(
            nn.Conv2d(128, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, channels, 1),
        )

    def _blend(self, sampled, score, valid, temp):
        sampled = torch.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0)
        logits = temp.clamp(1.0, 6.0) * torch.nan_to_num(score, nan=0.0)
        logits = logits.masked_fill(valid < 0.5, -1.0e4)
        weight = torch.softmax(logits, dim=1)
        none = valid.sum(dim=1, keepdim=True) < 0.5
        weight = torch.where(none, torch.zeros_like(weight), weight)
        fused = (weight[:, :, None] * sampled).sum(dim=1)
        conf = weight.amax(dim=1)
        conf = torch.where(none[:, 0], torch.zeros_like(conf), conf)
        return fused, conf[:, None]

    def _sample(self, feat: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        batch, cameras, channels = feat.shape[0], feat.shape[1], feat.shape[2]
        gh, gw = grid.shape[-3], grid.shape[-2]
        grid = torch.nan_to_num(grid, nan=0.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0)
        flat = feat.reshape(batch * cameras, channels, feat.shape[-2], feat.shape[-1])
        sampled = F.grid_sample(
            flat, grid.reshape(batch * cameras, gh, gw, 2),
            mode="bilinear", padding_mode="zeros", align_corners=True,
        )
        return sampled.reshape(batch, cameras, channels, gh, gw)

    def forward(self, photos: torch.Tensor, proj) -> torch.Tensor:
        dir_grid, dir_score, dir_valid, ground_grid, ground_score, ground_valid, _aim = proj
        rgb_dir, dir_conf = self._blend(self._sample(photos, dir_grid), dir_score, dir_valid, self.temp)
        rgb_ground, ground_conf = self._blend(
            self._sample(photos, ground_grid), ground_score, ground_valid, self.ground_temp,
        )
        color = torch.cat((rgb_dir, rgb_ground, dir_conf, ground_conf), dim=1)
        if color.shape[-2] == 512 and color.shape[-1] == 512:
            return self.fine(self.pack_fine(color))
        if color.shape[-2] != 256 or color.shape[-1] != 256:
            color = F.interpolate(color, size=(256, 256), mode="bilinear", align_corners=True)
        return self.net(self.pack(color))


class LocalMix(nn.Module):
    """Local residual on the token grid, inside the velocity.

    The last convolution starts at zero, so an untrained mix leaves the
    transformer sample unchanged. The blocks still run before this residual.
    """

    def __init__(self, dim: int):
        super().__init__()
        wide = dim * 4
        self.net = nn.Sequential(
            nn.Conv2d(dim, wide, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(wide, wide, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(wide, dim, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, length, dim = x.shape
        side = int(math.isqrt(length))
        if side * side != length:
            return x.new_zeros(x.shape)
        grid = x.reshape(batch * frames, side, side, dim).permute(0, 3, 1, 2)
        out = self.net(grid)
        return out.permute(0, 2, 3, 1).reshape(batch, frames, length, dim)


class LocalBlock(nn.Module):
    """Window attention and a local convolution. Global mixing stays in the trunk."""

    def __init__(self, dim: int, heads: int, window: int = 8):
        super().__init__()
        self.window = window
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = _SelfAttention(dim, heads)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm_c = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.cross = _CrossAttention(dim, heads)
        self.cross_face = _CrossAttention(dim, heads)
        nn.init.zeros_(self.cross_face.proj.weight)
        nn.init.zeros_(self.cross_face.proj.bias)
        # 1 keeps the pooled cameras. The trainer lowers it once the nine cells carry the attention.
        self.side_scale = nn.Parameter(torch.ones(()))
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = _MLP(dim, 4.0)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        with torch.no_grad():
            self.ada[-1].bias[2 * dim:3 * dim] = 0.2
            self.ada[-1].bias[5 * dim:6 * dim] = 0.2
        nn.init.normal_(self.conv.weight, std=0.02 / math.sqrt(dim * 9))
        nn.init.zeros_(self.conv.bias)

    def _window(self, x: torch.Tensor) -> torch.Tensor:
        batch, frames, length, dim = x.shape
        side = int(math.isqrt(length))
        window = self.window
        if side * side != length or side % window:
            flat = self.attn(x.reshape(batch * frames, length, dim))
            return flat.reshape(batch, frames, length, dim)
        cells = side // window
        grid = x.reshape(batch * frames, cells, window, cells, window, dim)
        grid = grid.permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, dim)
        grid = self.attn(grid)
        grid = grid.reshape(batch * frames, cells, cells, window, window, dim)
        grid = grid.permute(0, 1, 3, 2, 4, 5)
        return grid.reshape(batch, frames, length, dim)

    def forward(self, x, cond, vision, facing=None):
        batch, frames, length, dim = x.shape
        g1, b1, a1, g2, b2, a2 = self.ada(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + g1[:, None, None, :]) + b1[:, None, None, :]
        h = self._window(h)
        side = int(math.isqrt(length))
        grid = h.reshape(batch * frames, side, side, dim).permute(0, 3, 1, 2)
        h = h + self.conv(grid).permute(0, 2, 3, 1).reshape(batch, frames, length, dim)
        flat = h.reshape(batch * frames, length, dim)
        context = vision.reshape(batch * frames, vision.shape[2], dim)
        cross = self.cross(self.norm_c(flat), context).reshape(batch, frames, length, dim)
        side = self.side_scale.clamp(0.0, 1.0)
        h = h + side * cross
        if facing is not None:
            local = facing.reshape(batch * frames, length, facing.shape[-2], facing.shape[-1])
            faced = _attend_near(self.cross_face, flat, local).reshape(batch, frames, length, dim)
            h = h + (1.0 - side) * faced
        x = x + a1[:, None, None, :] * h
        h = self.norm2(x) * (1 + g2[:, None, None, :]) + b2[:, None, None, :]
        return x + a2[:, None, None, :] * self.mlp(h), cross


class LocalTrunk(nn.Module):
    """Wider local velocity branch. Camera attention is added after the small output layer."""

    def __init__(self, hidden: int, width: int = 768, depth: int = 8, heads: int = 12):
        super().__init__()
        self.in_proj = nn.Linear(hidden, width)
        self.cond_proj = nn.Linear(hidden, width)
        self.vision_proj = nn.Linear(hidden, width)
        self.blocks = nn.ModuleList(LocalBlock(width, heads) for _ in range(depth))
        self.out = nn.Linear(width, hidden)
        nn.init.normal_(self.out.weight, std=0.01 / math.sqrt(width))
        nn.init.zeros_(self.out.bias)
        self.feature_scale = nn.Parameter(torch.tensor(2.0))
        self.face_proj = nn.Linear(hidden, width)
        nn.init.normal_(self.face_proj.weight, std=0.02 / math.sqrt(hidden))
        nn.init.zeros_(self.face_proj.bias)
        self.face_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x, cond, vision, facing=None):
        hidden = self.in_proj(x)
        face = None
        if facing is not None:
            projected = self.face_proj(facing.to(dtype=hidden.dtype))
            if projected.dim() == hidden.dim():
                hidden = hidden + self.face_gain.clamp(0.0, 1.5) * projected
            else:
                face = projected
                hidden = hidden + self.face_gain.clamp(0.0, 1.5) * projected[..., 4, :]
        cond = self.cond_proj(cond)
        vision = self.vision_proj(vision)
        gathered = None
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                hidden, cross = checkpoint(block, hidden, cond, vision, face, use_reentrant=False)
            else:
                hidden, cross = block(hidden, cond, vision, face)
            half = cross.shape[-1] // 2
            pooled = 0.5 * (cross[..., :half] + cross[..., half:])
            gathered = pooled if gathered is None else gathered + pooled
        side = torch.stack([block.side_scale for block in self.blocks]).mean().clamp(0.0, 1.0)
        return self.out(hidden) + side * self.feature_scale * gathered / len(self.blocks)


class _RayHead(nn.Module):
    """Maps each cell's camera color onto a latent residual.

    The residual is part of the velocity. The sample is still noise minus
    that velocity, then the decoder.
    """

    def __init__(self, dim: int, out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.to_latent = nn.Linear(dim, out)
        nn.init.normal_(self.to_latent.weight, std=0.05)
        nn.init.zeros_(self.to_latent.bias)

    def forward(self, ray: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.net(ray))


class EdgeHead(nn.Module):
    """Local edge residual inside the velocity head.

    Global attention averages a 16×16 feature into one color. The camera
    gradient is already aligned to each output token. A 3×3 stack keeps that
    edge local, and the last layer starts at zero so the trunk is unchanged
    until it trains. The sample is still the trunk velocity plus this residual.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, hidden, 3, padding=1),
        )
        nn.init.normal_(self.net[0].weight, std=0.02)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, edges: torch.Tensor) -> torch.Tensor:
        if edges.dim() == 5:
            edges = edges[:, 0]
        return self.gain * self.net(edges)


class EdgeLatent(nn.Module):
    """Camera gradient written at latent resolution, inside each token cell."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, channels, 3, padding=1),
        )
        nn.init.normal_(self.net[0].weight, std=0.02)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, edges: torch.Tensor) -> torch.Tensor:
        if edges.dim() == 5:
            edges = edges[:, 0]
        return self.gain.clamp(0.0, 8.0) * self.net(edges)


def ray_edges(photos: torch.Tensor, grid: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Luminance gradient of the camera that faces each output token."""
    if photos.dim() == 4:
        photos = photos.unsqueeze(0)
    gray = photos.float().mean(dim=2, keepdim=True)
    dx = F.pad(gray[..., :, 1:] - gray[..., :, :-1], (0, 1, 0, 0))
    dy = F.pad(gray[..., 1:, :] - gray[..., :-1, :], (0, 0, 0, 1))
    feat = torch.cat((dx, dy), dim=2)
    batch, cameras, channels, height, width = feat.shape
    feat = feat.reshape(batch * cameras, channels, height, width)
    sample_grid = grid.to(device=feat.device, dtype=feat.dtype).reshape(batch * cameras, grid.shape[-3], grid.shape[-2], 2)
    sampled = F.grid_sample(feat, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled.view(batch, cameras, channels, grid.shape[-3], grid.shape[-2])
    scale = weight.to(device=sampled.device, dtype=sampled.dtype).view(batch, cameras, 1, grid.shape[-3], grid.shape[-2])
    return (sampled * scale).sum(dim=1)


class FaceRead(nn.Module):
    """Turns the ray-aligned feature grid into a latent residual.

    The color layer is the linear map from features to soft color. That map
    generalizes; a linear map into the codec latent does not. The lift learns
    the nonlinear step from that color field to the latent residual. Its last
    layer starts at zero, so the trunk velocity is unchanged until it trains.
    """

    def __init__(self, vision_dim: int, out_dim: int):
        super().__init__()
        self.color = nn.Conv2d(vision_dim, 3, 1)
        self.lift = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, out_dim, 3, padding=1),
        )
        nn.init.zeros_(self.color.weight)
        nn.init.zeros_(self.color.bias)
        nn.init.normal_(self.lift[0].weight, std=0.02)
        nn.init.zeros_(self.lift[0].bias)
        nn.init.zeros_(self.lift[-1].weight)
        nn.init.zeros_(self.lift[-1].bias)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        return self.lift(self.color(field).clamp(0, 1))


class _LatentSmooth(nn.Module):
    """Depthwise mix on the velocity map. Zero-init so a warm start is unchanged."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)
        self.gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = z.shape
        flat = z.reshape(batch * frames, channels, height, width)
        mixed = self.pw(F.gelu(self.dw(flat))).view(batch, frames, channels, height, width)
        return z + self.gain.clamp(0.0, 1.0) * mixed


class VideoMeanFlow(nn.Module):
    def __init__(self, hidden=384, depth=8, heads=6, frames=4, latent_channels=4, latent_size=16, tubelet=2, vision_dim=768):
        super().__init__()
        self.frames = frames
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.tubelet = tubelet
        side = latent_size // tubelet
        self.side = side
        self.patch = nn.Linear(latent_channels * tubelet * tubelet, hidden)
        spatial = _sincos_2d(side, side, hidden)
        temporal = _sincos_1d(frames, hidden)
        pos = spatial[None, :, :] + temporal[:, None, :]
        self.register_buffer("pos", pos, persistent=False)
        self.time = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.view = nn.Embedding(2, hidden)
        self.yaw_proj = nn.Sequential(nn.Linear(8, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        nn.init.zeros_(self.yaw_proj[-1].weight)
        nn.init.zeros_(self.yaw_proj[-1].bias)
        self.yaw_seen = nn.Linear(8, hidden)
        nn.init.zeros_(self.yaw_seen.weight)
        nn.init.zeros_(self.yaw_seen.bias)
        self.vision = nn.Linear(vision_dim, hidden)
        self.grad_embed = _GradKeys(hidden)
        self.face = nn.Linear(vision_dim, hidden)
        nn.init.normal_(self.face.weight, std=0.02)
        nn.init.zeros_(self.face.bias)
        self.token_face = nn.Linear(vision_dim, hidden)
        nn.init.zeros_(self.token_face.weight)
        nn.init.zeros_(self.token_face.bias)
        self.feature_gain = nn.Parameter(torch.ones(()))
        self.fine_pos = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.fine_pos.weight)
        nn.init.zeros_(self.fine_pos.bias)
        self.fine_camera = nn.Embedding(8, hidden)
        nn.init.zeros_(self.fine_camera.weight)
        self.fine_pixels = nn.Linear(vision_dim, hidden)
        nn.init.zeros_(self.fine_pixels.weight)
        nn.init.zeros_(self.fine_pixels.bias)
        self.stem = PixelStem(hidden)
        self.pixel_pos = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.pixel_pos.weight)
        nn.init.zeros_(self.pixel_pos.bias)
        self.pixel_camera = nn.Embedding(8, hidden)
        nn.init.zeros_(self.pixel_camera.weight)
        self.sharp = SharpHead(hidden)
        self.paint = PixelPaint(hidden, heads)
        self.refiner = Refiner()
        self.crisp = LatentCrisp(latent_channels)
        self.form = ViewSynth()
        self.use_paint = False
        self.residual = None
        self.blocks = nn.ModuleList(Block(hidden, heads) for _ in range(depth))
        self.ray_query = _RayEmbed(hidden)
        self.ray_key = _RayEmbed(hidden)
        self.ray_gather = RayGather(hidden)
        self.use_rays = False
        self.ray_cond = RayCond(hidden)
        self.ray_head = _RayHead(hidden, latent_channels * tubelet * tubelet)
        self.use_ray_cond = False
        self.ray_local = LocalLatent(latent_channels)
        self.use_local = False
        self.ray_cross = False
        self.scene = SceneNet()
        self.use_scene = False
        self._scene_parts = None
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.final = nn.Linear(hidden, latent_channels * tubelet * tubelet)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)
        self.smooth = _LatentSmooth(latent_channels)
        self.face_out = nn.Linear(vision_dim, latent_channels * tubelet * tubelet)
        nn.init.normal_(self.face_out.weight, std=0.01)
        nn.init.zeros_(self.face_out.bias)
        self.face_read = FaceRead(vision_dim, latent_channels * tubelet * tubelet)
        self.face_fold = nn.Linear(vision_dim, 14 * 14 * 3)
        nn.init.zeros_(self.face_fold.weight)
        nn.init.zeros_(self.face_fold.bias)
        self.register_buffer("patch_kernel", torch.zeros(vision_dim, 3, 14, 14), persistent=True)
        self.register_buffer("patch_bias", torch.zeros(vision_dim), persistent=True)
        self.register_buffer(
            "trunk_mean",
            torch.zeros(1, 1, latent_channels, latent_size, latent_size),
            persistent=True,
        )
        self._scene_codec = None

    def bind_codec(self, codec, mean: torch.Tensor, std: torch.Tensor) -> None:
        self._scene_codec = codec
        self.codec_mean = mean
        self.codec_std = std

    def _tokenize(self, z):
        b, t, c, h, w = z.shape
        tw = self.tubelet
        z = z.view(b, t, c, h // tw, tw, w // tw, tw)
        z = z.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
        z = z.view(b, t, self.side * self.side, c * tw * tw)
        # Four frames receive the full table. A live step sends one frame and
        # must use the temporal slot that frame was trained in; slot 0 is the
        # default when the caller has not counted ticks.
        tokens = self.patch(z)
        slot = getattr(self, "time_slot", None)
        if slot is not None and t == 1:
            return tokens + self.pos[int(slot):int(slot) + 1]
        return tokens + self.pos[:t]

    def _untokenize(self, tokens):
        b, t, _, p = tokens.shape
        tw = self.tubelet
        c = self.latent_channels
        tokens = tokens.view(b, t, self.side, self.side, c, tw, tw)
        tokens = tokens.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
        return tokens.view(b, t, c, self.side * tw, self.side * tw)

    def _yaw_features(self, yaw: torch.Tensor) -> torch.Tensor:
        freq = getattr(self, "_yaw_freq", None)
        if freq is None or freq.device != yaw.device or freq.dtype != yaw.dtype:
            freq = torch.arange(1, 5, device=yaw.device, dtype=yaw.dtype)
            self._yaw_freq = freq
        angle = yaw[:, None] * freq[None]
        return torch.cat((angle.sin(), angle.cos()), dim=-1)

    def _face(self, vision, grid, weight):
        """The DINO cell that faces each output token. A feature, not a color."""
        batch, frames, _count, channels = vision.shape
        cameras = grid.shape[1]
        side = grid.shape[-2]
        cells = int(math.isqrt(vision.shape[2] // cameras))
        feat = vision.reshape(batch * frames, cameras, cells, cells, channels)
        feat = feat.permute(0, 1, 4, 2, 3).reshape(batch * frames * cameras, channels, cells, cells)
        sample_grid = grid.to(device=feat.device, dtype=feat.dtype).expand(batch * frames, -1, -1, -1, -1)
        sample_grid = sample_grid.reshape(batch * frames * cameras, side, side, 2)
        sampled = F.grid_sample(feat, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        sampled = sampled.view(batch, frames, cameras, channels, side, side)
        scale = weight.to(device=sampled.device, dtype=sampled.dtype).view(batch, 1, cameras, 1, side, side)
        mixed = (sampled * scale).sum(dim=2)
        mixed = mixed.permute(0, 1, 3, 4, 2).reshape(batch, frames, side * side, channels)
        return mixed

    def forward(self, z, t, r, vision, view_id, yaw=None, edges_fine=None, face_grid=None, face_weight=None, **_rest):
        h = self._trunk(z, t, r, vision, view_id, yaw, edges_fine, face_grid, face_weight)
        return self.smooth(self._untokenize(self.final(h)))

    def _vision_keys(self, vision: torch.Tensor) -> torch.Tensor:
        batch, frames, count, channels = vision.shape
        cameras = 7
        if count % cameras:
            return self.vision(vision)
        grid = int(math.isqrt(count // cameras))
        if grid != 16:
            return self.vision(vision)
        raw = vision.view(batch, frames, cameras, grid, grid, channels)
        seen = self.vision(raw)
        pos = _sincos_2d(grid, grid, seen.shape[-1]).to(device=seen.device, dtype=seen.dtype)
        cam = self.fine_camera.weight[:cameras].to(dtype=seen.dtype)
        seen = seen + pos.view(1, 1, 1, grid, grid, -1) + cam.view(1, 1, cameras, 1, 1, -1)
        return seen.reshape(batch, frames, cameras * grid * grid, seen.shape[-1])

    def _trunk(self, z, t, r, vision, view_id, yaw, edges_fine=None, face_grid=None, face_weight=None):
        x = self._tokenize(z)
        if yaw is None:
            yaw = torch.zeros(z.shape[0], device=z.device, dtype=torch.float32)
        features = self._yaw_features(yaw)
        cond = (
            self.time(timestep_embedding(t))
            + self.time(timestep_embedding(t - r))
            + self.view(view_id)
            + self.yaw_proj(features)
        )
        seen = self._vision_keys(vision)
        # One fused C can condition every latent frame in a short Wan block.
        if seen.shape[1] == 1 and x.shape[1] > 1:
            seen = seen.expand(-1, x.shape[1], -1, -1).contiguous()
        geo = None
        if face_grid is not None and face_weight is not None:
            # Lift seven-camera DINO features onto the virtual-camera token grid.
            # This is the unified condition C from SanBengZi.md §2.3, used only
            # as cross-attention keys inside the mean-flow blocks.
            faced = self._face(vision, face_grid, face_weight)
            geo = self.face(faced.to(dtype=seen.dtype))
            if geo.shape[1] == 1 and x.shape[1] > 1:
                geo = geo.expand(-1, x.shape[1], -1, -1).contiguous()
            if geo.shape[2] != x.shape[2]:
                side = self.side
                mapped = geo.reshape(geo.shape[0], geo.shape[1], int(math.isqrt(geo.shape[2])), int(math.isqrt(geo.shape[2])), geo.shape[-1])
                mapped = F.interpolate(
                    mapped.permute(0, 1, 4, 2, 3).reshape(geo.shape[0] * geo.shape[1], geo.shape[-1], mapped.shape[2], mapped.shape[3]),
                    size=(side, side),
                    mode="bilinear",
                    align_corners=True,
                )
                geo = mapped.view(geo.shape[0], geo.shape[1], geo.shape[-1], side * side).permute(0, 1, 3, 2).contiguous()
        grad = None
        if edges_fine is not None:
            grad = self.grad_embed(edges_fine).to(dtype=seen.dtype)
            grad = grad[:, None].expand(-1, x.shape[1], -1, -1)
            if grad.shape[2] != x.shape[2]:
                side = self.side
                grid = int(math.isqrt(grad.shape[2]))
                mapped = grad.reshape(grad.shape[0] * grad.shape[1], grid, grid, grad.shape[-1]).permute(0, 3, 1, 2)
                mapped = F.adaptive_avg_pool2d(mapped, (side, side))
                grad = mapped.permute(0, 2, 3, 1).reshape(grad.shape[0], grad.shape[1], side * side, grad.shape[-1])
        long = x.shape[2] >= 2048
        for block in self.blocks:
            x = self._run_block(block, x, cond, seen, geo, long, None, grad)
        scale, shift = self.final_ada(cond).chunk(2, dim=-1)
        return self.final_norm(x) * (1 + scale[:, None, None, :]) + shift[:, None, None, :]

    def grow_local(self, depth: int) -> int:
        return len(self.blocks)

    def _run_block(self, block, x, cond, seen, seen_fine, long, near=None, detail=None):
        if long and self.training and torch.is_grad_enabled():
            out, _ = checkpoint(block, x, cond, seen, seen_fine, detail, near, use_reentrant=False)
            return out
        out, _ = block(x, cond, seen, seen_fine, detail, near)
        return out

    def grow_depth(self, depth: int) -> int:
        """Append identity blocks. Their output gates start at zero."""
        current = self.blocks[0]
        dim = current.spatial.qkv.in_features
        heads = current.spatial.heads
        device = current.spatial.qkv.weight.device
        dtype = current.spatial.qkv.weight.dtype
        while len(self.blocks) < depth:
            self.blocks.append(Block(dim, heads).to(device=device, dtype=dtype))
        return len(self.blocks)

    def _near_cells(self, seen, grid, weight):
        """Nine encoder cells around the ray that hits each output token."""
        if grid is None or weight is None:
            return None
        if grid.dim() == 4:
            grid = grid.unsqueeze(0)
            weight = weight.unsqueeze(0)
        batch, frames, count, dim = seen.shape
        cameras = int(grid.shape[1])
        if cameras == 0 or count % cameras:
            return None
        cells = int(math.isqrt(count // cameras))
        if cells * cells * cameras != count or int(grid.shape[-2]) != self.side:
            return None
        side = self.side
        feat = seen.reshape(batch, frames, cameras, cells, cells, dim)
        grid = grid.to(device=seen.device, dtype=torch.float32)
        weight = weight.to(device=seen.device, dtype=torch.float32)
        camera = weight.argmax(dim=1)
        chosen = torch.gather(
            grid, 1, camera.unsqueeze(1).unsqueeze(-1).expand(batch, 1, side, side, 2),
        ).squeeze(1)
        unit = (chosen + 1.0) * 0.5
        center_x = (unit[..., 0] * cells).long().clamp(0, cells - 1)
        center_y = (unit[..., 1] * cells).long().clamp(0, cells - 1)
        batch_index = torch.arange(batch, device=seen.device)[:, None, None, None]
        frame_index = torch.arange(frames, device=seen.device)[None, :, None, None]
        cam = camera[:, None].expand(batch, frames, side, side)
        patches = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = (center_y + dy).clamp(0, cells - 1)[:, None].expand(batch, frames, side, side)
                xx = (center_x + dx).clamp(0, cells - 1)[:, None].expand(batch, frames, side, side)
                patches.append(feat[batch_index, frame_index, cam, yy, xx])
        stacked = torch.stack(patches, dim=-2)
        valid = (weight.amax(dim=1) > 1e-4).to(dtype=stacked.dtype)
        stacked = stacked * valid[:, None, :, :, None, None]
        return stacked.reshape(batch, frames, side * side, 9, dim)

    def _split_vision(self, vision: torch.Tensor):
        """A 16×16 grid keeps the pooled 8×8 path and also feeds the detail branch."""
        batch, frames, count, channels = vision.shape
        cameras = 7
        if count % cameras:
            return vision, None
        grid = int(math.isqrt(count // cameras))
        if grid != 16:
            return vision, None
        raw = vision.view(batch, frames, cameras, grid, grid, channels)
        raw = raw.permute(0, 1, 2, 5, 3, 4).reshape(batch * frames * cameras, channels, grid, grid)
        pooled = F.avg_pool2d(raw, 2)
        pooled = pooled.view(batch, frames, cameras, channels, 8, 8)
        pooled = pooled.permute(0, 1, 2, 4, 5, 3).reshape(batch, frames, cameras * 64, channels)
        return pooled, vision

    def _fine_place(self, seen: torch.Tensor) -> torch.Tensor:
        count = seen.shape[-2]
        cameras = 7
        per = count // cameras
        grid = int(math.isqrt(per))
        key = (grid, str(seen.device), seen.dtype)
        cached = getattr(self, "_fine_cache", None)
        if self.training or cached is None or cached[0] != key:
            pos = _sincos_2d(grid, grid, seen.shape[-1]).to(device=seen.device, dtype=seen.dtype)
            pos = self.fine_pos(pos)
            cam = self.fine_camera.weight[:cameras].to(dtype=seen.dtype)
            placed = (pos.unsqueeze(0) + cam.unsqueeze(1)).reshape(1, 1, count, seen.shape[-1])
            if not self.training:
                self._fine_cache = (key, placed)
            return placed
        return cached[1]

    def _pixel_place(self, detail: torch.Tensor) -> torch.Tensor:
        count = detail.shape[-2]
        cameras = 7
        per = count // cameras
        grid = int(math.isqrt(per))
        pos = _sincos_2d(grid, grid, detail.shape[-1]).to(device=detail.device, dtype=detail.dtype)
        pos = self.pixel_pos(pos)
        cam = self.pixel_camera.weight[:cameras].to(dtype=detail.dtype)
        return (pos.unsqueeze(0) + cam.unsqueeze(1)).reshape(1, 1, count, detail.shape[-1])


class PixelStem(nn.Module):
    """Stride-8 features. A 256 camera becomes 32×32 tokens that still carry local color."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, dim, 4, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.net(images)
        return feat.flatten(2).transpose(1, 2).contiguous()


class SharpHead(nn.Module):
    """Zero-start residual on the decoded view. 64×64 tokens become a 256 image."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, 3 * 16)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.paint = nn.Linear(dim, 3 * 16)
        nn.init.normal_(self.paint.weight, std=1e-3)
        nn.init.zeros_(self.paint.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self._shuffle(self.proj(self.norm(tokens)))

    def from_pixels(self, tokens: torch.Tensor) -> torch.Tensor:
        return self._shuffle(self.paint(tokens))

    def _shuffle(self, value: torch.Tensor) -> torch.Tensor:
        batch, frames, count, _ = value.shape
        side = int(math.isqrt(count))
        value = value.view(batch * frames, side, side, 3, 4, 4)
        value = value.permute(0, 3, 1, 4, 2, 5).contiguous()
        return value.view(batch, frames, 3, side * 4, side * 4)


class ViewSynth(nn.Module):
    """Synthesizes the missing detail from encoded cameras and the generated view.

    The seven images are encoded, then one virtual camera samples those features.
    A zero-start residual is added to the mean-flow decode. Camera pixels are not copied.
    """

    def __init__(self, size: int = 512):
        super().__init__()
        self.size = size
        self.lift = nn.Conv2d(3, 16, 1, bias=False)
        nn.init.zeros_(self.lift.weight)
        with torch.no_grad():
            self.lift.weight[:3].copy_(torch.eye(3).reshape(3, 3, 1, 1))
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)
        self.dec = nn.Sequential(
            nn.Conv2d(19, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 3, 3, padding=1),
        )
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)
        self.skip = nn.Conv2d(16, 3, 1, bias=False)
        nn.init.zeros_(self.skip.weight)

    def forward(self, photos, yaw: float, rig: dict, base: torch.Tensor, pitch: float = 0.0, frames=None, sizes=None) -> torch.Tensor:
        from .rays import frame_tensor, warp_features

        feats = []
        if frames is None:
            if isinstance(photos, torch.Tensor):
                photos = list(photos)
            sizes = []
            frames = []
            for photo in photos:
                if photo.shape[-1] == 3:
                    src_h, src_w = int(photo.shape[0]), int(photo.shape[1])
                else:
                    src_h, src_w = int(photo.shape[-2]), int(photo.shape[-1])
                sizes.append((src_h, src_w))
                frames.append(frame_tensor(photo, self.size))
        for frame in frames:
            if frame.shape[-1] == 3:
                frame = frame.permute(2, 0, 1)
            if frame.dtype == torch.uint8:
                frame = frame.to(device=base.device, dtype=torch.float32).div_(255.0)
            else:
                frame = frame.to(device=base.device, dtype=torch.float32)
            feats.append(self.enc(frame[None])[0] + self.lift(frame))
        warped = warp_features(feats, yaw, rig, sizes, pitch=pitch, size=base.shape[-1])
        detail = self.dec(torch.cat((warped, base), dim=0)[None]) + self.skip(warped)[None]
        return 0.5 * torch.tanh(detail[0])


class LatentCrisp(nn.Module):
    """Adds the missing mid frequencies of the generated latent. It never sees a camera."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = latent.shape
        flat = latent.reshape(batch * frames, channels, height, width)
        return torch.tanh(self.net(flat)).reshape(batch, frames, channels, height, width)


class Refiner(nn.Module):
    """Residual from the scene model. A 32×32 bottleneck cannot draw a camera seam."""

    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(6, 48, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.up = nn.Sequential(
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 3, 3, padding=1),
        )
        nn.init.zeros_(self.up[-1].weight)
        nn.init.zeros_(self.up[-1].bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        hidden = self.down(image)
        hidden = F.interpolate(hidden, scale_factor=4, mode="bilinear", align_corners=False)
        return 0.5 * torch.tanh(self.up(hidden))


class PixelPaint(nn.Module):
    """One 32×32 canvas attends to the camera cells, then a conv draws the residual."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1024, dim) * 0.02)
        self.yaw = nn.Linear(8, dim)
        nn.init.zeros_(self.yaw.weight)
        nn.init.zeros_(self.yaw.bias)
        self.attn = _CrossAttention(dim, heads)
        self.up = nn.Sequential(
            nn.Conv2d(dim, 96, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(96, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 3 * 16, 1),
        )
        nn.init.zeros_(self.up[-1].weight)
        nn.init.zeros_(self.up[-1].bias)

    def forward(self, detail: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        batch, frames, _, _ = detail.shape
        query = self.query.unsqueeze(0) + self.yaw(features)[:, None, :]
        sheets = []
        for frame in range(frames):
            feat = self.attn(query, detail[:, frame])
            feat = feat.transpose(1, 2).reshape(batch, -1, 32, 32)
            value = self.up(feat)
            value = value.view(batch, 3, 4, 4, 64, 64)
            value = value.permute(0, 1, 4, 2, 5, 3).contiguous()
            sheets.append(value.view(batch, 3, 256, 256))
        return torch.stack(sheets, dim=1)


def bind_edge(model, fine: float = 3.0, coarse: float = 0.5) -> None:
    return


def bind_face(model, side: float = 0.35) -> None:
    return


def bind_near(model, force: bool = False) -> None:
    return


def bind_fine(model) -> None:
    return


def load_weights(model, state):
    """Older checkpoints leave the yaw, detail and sharp branches at zero."""
    own = model.state_dict()
    state = {key: value for key, value in state.items() if key in own and own[key].shape == value.shape}
    missing, unexpected = model.load_state_dict(state, strict=False)
    extra = [
            key for key in missing
            if not key.startswith(("yaw_", "fine_", "stem", "sharp", "pixel_", "paint", "refiner", "crisp", "form", "ray_", "scene", "cell_", "local_mix", "local_trunk", "face", "trunk_mean", "patch_", "token_face", "edge_", "grad_embed", "smooth"))
            and not key.endswith(("camera", "feature_gain", "feature_scale", "geo_scale"))
            and "cross_fine" not in key
            and "cross_pixel" not in key
            and "fine_temp" not in key
            and "cross_near" not in key
            and "cross_grad" not in key
            and "cross_geo" not in key
            and "grad_scale" not in key
            and "near_trunk" not in key
            and "hold" not in key
            and "ray_logit" not in key
        ]
    if extra or unexpected:
        raise RuntimeError(f"weight mismatch missing={extra} unexpected={unexpected}")
