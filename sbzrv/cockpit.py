"""In-console drive: seven cameras are encoded, then one virtual camera is sampled.

The picture on screen is that single sample. A cruise checkpoint starts each
later frame from the previous latent plus a little noise. Direction buttons
change its yaw, and a yaw jump raises that noise for one frame.
"""

from __future__ import annotations

import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from .autoencoder import load_codec
from .config import ROOT, Config
from .encoder import DinoV2Encoder, patch_tokens
from .forward_demo import RING, _logs, _nearest, _stamps
from .infer import CRUISE_NOISE, SWITCH_NOISE, sample
from .model import VideoMeanFlow, load_weights, ray_edges
from .preview import _font
from .rays import facing, project_square, rigs, square_tensor


W, H = 1440, 810
CELL = 148
GAP = 10
VIEW = 500
BG = (0, 0, 0)
AMBER = (232, 168, 74)
INK = (232, 230, 227)
QUIET = (154, 150, 144)
NAMES = (
    (5, "左后"),
    (3, "左侧"),
    (1, "左前"),
    (0, "前"),
    (2, "右前"),
    (4, "右侧"),
    (6, "右后"),
)


_READERS = ThreadPoolExecutor(max_workers=7)


def _files(log: str, camera: str) -> list[int]:
    folder = ROOT / "data" / "av2" / log / "cameras" / camera
    return sorted(int(path.stem) for path in folder.glob("*.jpg") if path.stat().st_size > 1000)


def _playable(log: str) -> tuple[list[int], dict[int, dict[str, int]]]:
    """Frames whose seven cameras each have a picture near the front stamp."""
    front = _stamps(log, "front")
    have = {camera: _files(log, camera) for camera in RING}
    indices = []
    rows = {}
    for index, stamp in enumerate(front):
        row = {}
        for camera in RING:
            stamps = have[camera]
            if not stamps:
                row = {}
                break
            try:
                row[camera] = _nearest(stamps, stamp)
            except RuntimeError:
                row = {}
                break
        if len(row) == len(RING):
            indices.append(index)
            rows[index] = row
    return indices, rows


def _read_camera(path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    side = min(width, height)
    x0 = (width - side) // 2
    extra = height - side
    y0 = int(extra * 0.72) if extra > 0 else 0
    image = image.crop((x0, y0, x0 + side, y0 + side)).resize((256, 256), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32).copy()
    return torch.from_numpy(array).permute(2, 0, 1).div(255.0)


class _CapturedStep:
    """Replays the encoder and the one-step sample without launching each kernel again."""

    def __init__(self, encoder, model, noise, device):
        self.encoder = encoder
        self.model = model
        self.noise = noise
        self.batch = torch.empty(7, 3, 256, 256, device=device)
        self.yaw = torch.zeros(1, device=device)
        self.view = torch.zeros(1, dtype=torch.long, device=device)
        self.query_rays = torch.zeros(1, 4096, 3, device=device)
        self.key_rays = torch.zeros(1, 7 * 64 * 64, 3, device=device)
        self.plain = torch.zeros(1, 1, 1, 768, device=device)
        self.face_grid = torch.zeros(1, 7, 64, 64, 2, device=device)
        self.face_weight = torch.zeros(1, 7, 64, 64, device=device)
        self.use_face = True
        self.use_edge = False
        self.use_fine = True
        self.use_near = False
        self.edges = torch.zeros(1, 2, 64, 64, device=device)
        self.edges_fine = torch.zeros(1, 2, 128, 128, device=device)
        self.graph = None
        self.out = None
        self._capture()

    def _run(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.encoder.forward_images(self.batch, pooled=False)
            return sample(
                self.model, self.noise.shape, tokens.reshape(1, 1, -1, 768),
                self.view, noise=self.noise, yaw=self.yaw,
                face_grid=self.face_grid if self.use_face or self.use_near else None,
                face_weight=self.face_weight if self.use_face or self.use_near else None,
                edges=self.edges if self.use_edge else None,
                edges_fine=self.edges_fine if self.use_fine else None,
            )

    def _capture(self):
        self.graph = None

    def __call__(self, batch, yaw, query_rays, key_rays, view_proj=None, face_grid=None, face_weight=None, edges=None, edges_fine=None):
        self.batch.copy_(batch)
        self.yaw.copy_(yaw)
        if face_grid is not None and face_weight is not None:
            self.face_grid.copy_(face_grid)
            self.face_weight.copy_(face_weight)
        if edges is not None:
            self.edges.copy_(edges)
        if edges_fine is not None:
            self.edges_fine.copy_(edges_fine)
        if self.graph is None:
            return self._run()
        self.graph.replay()
        return self.out


def _open_sharp(log: str, row: dict[str, int]):
    """Full-frame square at 512. The mean-flow reads these pixels; they are not shown."""
    folder = ROOT / "data" / "av2" / log / "cameras"
    squares = []
    for camera in RING:
        image = cv2.imread(str(folder / camera / f"{row[camera]}.jpg"), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        squares.append(square_tensor(torch.from_numpy(image), 512))
    return torch.stack(squares, 0)


def _open_live(log: str, row: dict[str, int]):
    """Encoder squares only. The displayed scene is the sample, never these pixels."""
    folder = ROOT / "data" / "av2" / log / "cameras"
    paths = [folder / camera / f"{row[camera]}.jpg" for camera in RING]
    squares = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        side = min(width, height)
        x0 = (width - side) // 2
        y0 = int((height - side) * 0.72) if height > side else 0
        crop = cv2.resize(image[y0:y0 + side, x0:x0 + side], (256, 256), interpolation=cv2.INTER_LINEAR)
        squares.append(torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).float().div(255.0))
    return torch.stack(squares, 0)


def _runtime(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["config"])
    codec = load_codec(ckpt, cfg, device).eval()
    model = VideoMeanFlow(
        hidden=cfg.hidden,
        depth=cfg.depth,
        heads=cfg.heads,
        frames=cfg.frames,
        latent_channels=cfg.latent_channels,
        latent_size=cfg.latent_size,
        tubelet=cfg.tubelet,
        vision_dim=cfg.vision_dim,
    ).to(device).eval()
    load_weights(model, ckpt["model"])
    model.bind_codec(codec, ckpt["mean"].to(device), ckpt["std"].to(device))
    model.cruise_noise = float(ckpt.get("cruise_noise", CRUISE_NOISE))
    model.switch_noise = float(ckpt.get("switch_noise", SWITCH_NOISE))
    return codec, model, ckpt["mean"].to(device), ckpt["std"].to(device)


def _photo(frame: torch.Tensor, size: int, sharpen: bool) -> Image.Image:
    array = (frame.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    image = Image.fromarray(array, mode="RGB")
    if sharpen:
        image = image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=130, threshold=1))
    return image.resize((size, size), Image.Resampling.LANCZOS)


def _layout():
    row = len(NAMES) * CELL + (len(NAMES) - 1) * GAP
    x0 = (W - row) // 2
    y = 48
    spots = []
    for index, (camera, _name) in enumerate(NAMES):
        spots.append((x0 + index * (CELL + GAP), y + 24, camera))
    left = (W - VIEW) // 2
    top = y + 24 + CELL + 28
    return spots, left, top


def _chrome() -> Image.Image:
    card = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(card)
    draw.text((28, 18), "七路输入  实时", fill=QUIET, font=_font(16))
    spots, left, top = _layout()
    y = 48
    for x, _photo_y, camera in spots:
        name = next(label for cam, label in NAMES if cam == camera)
        draw.text((x, y), name, fill=AMBER if camera == 0 else QUIET, font=_font(15))
        draw.rectangle((x, y + 24, x + CELL - 1, y + 24 + CELL - 1), outline=AMBER if camera == 0 else (58, 56, 52), width=2)
    draw.text((left, top - 26), "当前七路生成", fill=AMBER, font=_font(16))
    draw.rectangle((left, top, left + VIEW - 1, top + VIEW - 1), outline=AMBER, width=2)
    return card


def _jpeg(base: Image.Image, cells: list[Image.Image], view: torch.Tensor, clock: float, ms: float, yaw: float, pitch: float) -> bytes:
    card = base.copy()
    spots, left, top = _layout()
    draw = ImageDraw.Draw(card)
    for (x, y, camera), photo in zip(spots, cells):
        card.paste(photo, (x, y))
        draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), outline=AMBER if camera == 0 else (58, 56, 52), width=2)
    card.paste(_photo(view, VIEW, sharpen=False), (left, top))
    draw.rectangle((left, top, left + VIEW - 1, top + VIEW - 1), outline=AMBER, width=2)
    draw.rectangle((W - 420, 8, W - 12, 36), fill=BG)
    draw.text((W - 28, 18), f"{yaw:.0f}°  {pitch:+.0f}°   {clock:05.2f} s   {ms:.0f} ms", fill=INK, font=_font(16), anchor="ra")
    buffer = io.BytesIO()
    card.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


class Session:
    def __init__(self):
        self._cond = threading.Condition()
        self.running = False
        self._stop = threading.Event()
        self.jpeg = None
        self.seq = 0
        self._yaw = 0.0
        self._pitch = 0.0
        self._paused = False
        self._wanted = None
        self._switch = False
        self.status = {
            "running": False,
            "phase": "按下开始行驶。七路画面编码后由场景模型生成，可环绕视角。",
            "yaw": 0.0,
            "pitch": 0.0,
            "paused": False,
            "fps": 0.0,
            "frame": 0,
            "total": 0,
            "ms": 0.0,
            "log": "",
            "seq": 0,
        }

    def snapshot(self) -> dict:
        with self._cond:
            return dict(self.status)

    def set_yaw(self, degrees: float):
        degrees = float(degrees) % 360.0
        with self._cond:
            self._yaw = degrees * math.pi / 180.0
            self.status["yaw"] = degrees

    def set_pitch(self, degrees: float):
        degrees = max(-30.0, min(30.0, float(degrees)))
        with self._cond:
            self._pitch = degrees
            self.status["pitch"] = degrees

    def set_clip(self, prefix: str):
        """Ask the running drive to play this trip. The model stays loaded."""
        with self._cond:
            self._wanted = str(prefix)
            self._switch = True
            self.status["log"] = str(prefix)[:8]
            self._cond.notify_all()

    def _take_switch(self):
        with self._cond:
            if not self._switch:
                return False, self._wanted
            self._switch = False
            return True, self._wanted

    def _pending_switch(self) -> bool:
        with self._cond:
            return self._switch

    def set_paused(self, paused: bool):
        with self._cond:
            self._paused = bool(paused)
            self.status["paused"] = self._paused
            if self.running:
                self.status["phase"] = "暂停" if self._paused else "行驶"

    def stop(self):
        self._stop.set()
        with self._cond:
            self.running = False
            self.status["running"] = False
            self.status["phase"] = "已停止"
            self._cond.notify_all()

    def wait(self, seq: int, timeout: float = 0.5):
        with self._cond:
            if self.seq == seq:
                self._cond.wait(timeout=timeout)
            return self.seq, self.jpeg, self.running

    def frame(self) -> bytes | None:
        with self._cond:
            return self.jpeg

    def _publish(self, jpeg: bytes, **fields):
        with self._cond:
            self.jpeg = jpeg
            self.seq += 1
            fields["seq"] = self.seq
            self.status.update(fields)
            self._cond.notify_all()

    def _phase(self, phase: str, **fields):
        with self._cond:
            self.status.update(phase=phase, **fields)
            self._cond.notify_all()

    def run(self):
        self._stop.clear()
        with self._cond:
            self._paused = False
            self.running = True
            self.status.update(running=True, paused=False, phase="加载模型", frame=0, ms=0.0, fps=0.0)
        try:
            self._drive()
        finally:
            with self._cond:
                self.running = False
                self.status["running"] = False
                if self.status["phase"] not in ("已停止",) and not self.status["phase"].startswith("失败"):
                    self.status["phase"] = "已停止"
                self._cond.notify_all()

    @torch.inference_mode()
    def _drive(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        weights = ROOT / "outputs" / "sbzrv.pt"
        for name in ("sbzrv_mean_run.pt", "sbzrv_mean.pt", "sbzrv_form.pt", "sbzrv_crisp.pt", "sbzrv_clear.pt", "sbzrv_cruise.pt", "sbzrv_detail.pt", "sbzrv_sharp.pt", "sbzrv_orbit.pt"):
            candidate = ROOT / "outputs" / name
            if not candidate.is_file():
                continue
            if name == "sbzrv_mean_run.pt":
                weights = candidate
                break
            if name in ("sbzrv_mean.pt", "sbzrv_form.pt", "sbzrv_crisp.pt", "sbzrv_clear.pt"):
                probe = torch.load(candidate, map_location="cpu", weights_only=False)
                if name == "sbzrv_mean.pt" and not probe.get("mean_ready"):
                    continue
                if name == "sbzrv_form.pt" and not probe.get("form_ready"):
                    continue
                if name == "sbzrv_crisp.pt" and not probe.get("crisp_ready"):
                    continue
                if name not in ("sbzrv_mean.pt", "sbzrv_form.pt") and not probe.get("scene_model"):
                    continue
            weights = candidate
            break
        with self._cond:
            chosen = self._wanted or ""
        self._phase("加载模型", running=True, log=chosen[:8])
        codec, model, mean, std = _runtime(weights, device)
        model.use_rays = False
        model.use_scene = False
        model.use_ray_cond = False
        model.use_local = False
        model.use_cell = False
        kind = "Wan" if int(model.latent_size) == 64 and int(model.latent_channels) == 16 and int(model.tubelet) == 1 else "几何条件键"
        print(
            f"实车权重 {weights.name}  {len(model.blocks)}层交叉注意力  {kind}  "
            f"巡航 {model.cruise_noise:.1f}  切换 {model.switch_noise:.1f}",
            flush=True,
        )
        encoder = DinoV2Encoder().to(device).eval()
        model.time_slot = 3
        torch.manual_seed(0)
        noise = torch.randn((1, 1, model.latent_channels, model.latent_size, model.latent_size), device=device)
        view_id = torch.zeros(1, dtype=torch.long, device=device)
        shape = (1, 1, model.latent_channels, model.latent_size, model.latent_size)
        base = _chrome()
        jobs: Queue = Queue(maxsize=1)
        clock = {"previous": time.perf_counter()}
        loader = ThreadPoolExecutor(max_workers=1)

        def compose():
            while True:
                item = jobs.get()
                if item is None:
                    return
                picture, photos, mark, elapsed, step, yaw, pitch, paused, clip_name, total = item
                cells = [_photo(photos[camera], CELL, sharpen=False) for camera, _name in NAMES]
                jpeg = _jpeg(base, cells, picture, mark, elapsed, yaw, pitch)
                now = time.perf_counter()
                fps = 1.0 / max(now - clock["previous"], 1e-3)
                clock["previous"] = now
                self._publish(
                    jpeg,
                    running=True,
                    phase="暂停" if paused else "行驶",
                    paused=paused,
                    fps=fps,
                    frame=step + 1,
                    total=total,
                    ms=elapsed,
                    yaw=yaw,
                    pitch=pitch,
                    log=clip_name,
                )

        worker = threading.Thread(target=compose, daemon=True)
        worker.start()
        step_graph = _CapturedStep(encoder, model, noise, device)
        table = rigs()
        rig = None
        log = None
        indices = []
        rows = {}
        pending = None
        origin = time.perf_counter()
        frame = 0
        carried = None
        carried_yaw = None
        photos = None
        held_step = 0
        try:
            while not self._stop.is_set():
                switched, wanted = self._take_switch()
                if log is None or switched:
                    if pending is not None:
                        try:
                            pending.result()
                        except Exception:
                            pass
                    try:
                        new_log, new_indices, new_rows = self._clip(wanted if switched else self._wanted)
                        new_rig = {
                            key: value.to(device) if torch.is_tensor(value) else value
                            for key, value in table[new_log].items()
                        }
                    except (RuntimeError, KeyError) as exc:
                        self._phase(str(exc), running=True)
                        if log is None:
                            break
                        continue
                    log, indices, rows, rig = new_log, new_indices, new_rows, new_rig
                    frame = 0
                    photos = None
                    origin = time.perf_counter()
                    pending = loader.submit(_open_live, log, rows[indices[0]])
                with self._cond:
                    paused = self._paused
                    yaw = self._yaw
                    pitch = self._pitch
                if photos is None or not paused:
                    held_step = frame % len(indices)
                    photos = pending.result()
                    nxt = indices[(held_step + 1) % len(indices)]
                    pending = loader.submit(_open_live, log, rows[nxt])
                step = held_step
                started = time.perf_counter()
                batch = photos.to(device, non_blocking=True)
                yaw_t = torch.tensor([yaw], device=device)
                query_rays = key_rays = None
                view_proj = None
                need_edges = step_graph.use_face or step_graph.use_edge or step_graph.use_fine or step_graph.use_near
                face_grid, face_weight = facing(yaw, rig, side=64, pitch=pitch) if need_edges else (None, None)
                edge_map = ray_edges(batch.unsqueeze(0), face_grid, face_weight) if step_graph.use_edge else None
                if step_graph.use_fine:
                    fine_grid, fine_weight = facing(yaw, rig, side=128, pitch=pitch)
                    edge_fine = ray_edges(batch.unsqueeze(0), fine_grid, fine_weight)
                else:
                    edge_fine = None
                level = 1.0
                if carried is not None and model.cruise_noise > 0:
                    turn = abs((yaw - (carried_yaw if carried_yaw is not None else yaw) + math.pi) % (2 * math.pi) - math.pi)
                    level = model.switch_noise if turn > math.radians(2.0) else model.cruise_noise
                if level >= 1.0 and step_graph is not None:
                    latent = step_graph(batch, yaw_t, query_rays, key_rays, view_proj, face_grid, face_weight, edge_map, edge_fine)
                else:
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        tokens = encoder.forward_images(batch, pooled=False)
                        vision = tokens.reshape(1, 1, -1, tokens.shape[-1])
                        pixels = None
                        photos_in = None
                        if level >= 1.0:
                            latent = sample(
                                model, shape, vision, view_id, noise=noise, yaw=yaw_t, pixels=pixels,
                                query_rays=query_rays, key_rays=key_rays, photos=photos_in, view_proj=view_proj,
                                face_grid=face_grid, face_weight=face_weight, edges=edge_map, edges_fine=edge_fine,
                            )
                        else:
                            latent = sample(
                                model, shape, vision, view_id,
                                z_prev=carried, noise_level=level, yaw=yaw_t, pixels=pixels,
                                query_rays=query_rays, key_rays=key_rays, photos=photos_in, view_proj=view_proj,
                                face_grid=face_grid, face_weight=face_weight, edges=edge_map, edges_fine=edge_fine,
                            )
                carried = latent.detach().to(dtype=torch.float32).clone()
                carried_yaw = yaw
                picture = codec.decode(latent.float() * std + mean).clamp(0, 1)[0, 0]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - started) * 1000
                jobs.put((
                    picture.cpu(), photos, step / 20.0, elapsed, step,
                    math.degrees(yaw) % 360.0, pitch, paused, log[:8], len(indices),
                ))
                if paused:
                    stamp = (yaw, pitch)
                    while not self._stop.is_set():
                        if self._pending_switch():
                            break
                        with self._cond:
                            paused = self._paused
                            yaw = self._yaw
                            pitch = self._pitch
                        if not paused or (yaw, pitch) != stamp:
                            break
                        if self._stop.wait(0.05):
                            break
                    if not paused:
                        origin = time.perf_counter() - frame / 20.0
                    continue
                frame += 1
                delay = origin + frame / 20.0 - time.perf_counter()
                if delay > 0 and self._stop.wait(delay):
                    break
        finally:
            if pending is not None:
                pending.cancel()
            loader.shutdown(wait=False, cancel_futures=True)
            jobs.put(None)
            worker.join(timeout=2)

    def _clip(self, prefix: str | None = None):
        logs = _logs()
        if prefix:
            matches = [log for log in logs if log.startswith(prefix)]
            if not matches:
                raise RuntimeError(f"没有这段行程 {prefix}")
            logs = matches
        for log in logs:
            indices, rows = _playable(log)
            if indices:
                return log, indices, rows
        if prefix:
            raise RuntimeError(f"{prefix} 没有对齐的七路画面")
        raise RuntimeError("还没有一段七路画面")


session = Session()
