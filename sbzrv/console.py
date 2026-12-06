"""Local evaluation console for the laptop SanBengZi model.

Serves a page that shows the driving metrics, the path overlay, recorded
pictures, and the demo videos. It can recompute the driving head and start
or stop a demo render. It does not train either network.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch

from .cockpit import session
from .config import ROOT
from .drive_policy import controls_from_waypoints
from .train_drive import HOLDOUT, TRAIN
from .vehicle import load_drive


PAGE = Path(__file__).with_name("console.html")
EVAL_PATH = ROOT / "outputs" / "eval_drive.json"
DRIVE_CKPT = ROOT / "outputs" / "sbzrv_drive.pt"
LABELS = ROOT / "outputs" / "drive_labels.pt"
CACHE = ROOT / "outputs" / "cache_av2_s8_f4_256_street.pt"
HOST = "127.0.0.1"

MEDIA = {
    "forward_demo.mp4": ROOT / "outputs" / "forward_demo.mp4",
    "live_drive.mp4": ROOT / "outputs" / "live_drive.mp4",
    "demo.mp4": ROOT / "outputs" / "demo.mp4",
    "drive_route.mp4": ROOT / "outputs" / "drive_route.mp4",
    "preview.png": ROOT / "outputs" / "preview.png",
    "scene_check.png": ROOT / "outputs" / "scene_check.png",
    "gen_lines.png": ROOT / "outputs" / "gen_lines.png",
    "forward_frame_0.png": ROOT / "outputs" / "forward_frame_0.png",
    "forward_frame_180.png": ROOT / "outputs" / "forward_frame_180.png",
    "pair_check.png": ROOT / "outputs" / "pair_check.png",
}

TASKS = {
    "forward": ("前行演示", ["-m", "sbzrv.forward_demo"]),
    "live": ("实时记录", ["-m", "sbzrv.live"]),
    "compare": ("对比演示", ["-m", "sbzrv.demo"]),
}

_lock = threading.Lock()
_job = {
    "running": False,
    "task": "",
    "title": "",
    "log": "",
    "exit": None,
}
_proc: subprocess.Popen | None = None


def _venv_python() -> Path:
    candidate = ROOT / ".venv" / "Scripts" / "python.exe"
    if candidate.is_file():
        return candidate
    return Path(os.environ.get("PYTHON", "python"))


def _file_info(path: Path) -> dict:
    if not path.is_file():
        return {"exists": False}
    stat = path.stat()
    return {"exists": True, "bytes": stat.st_size, "mtime": stat.st_mtime}


def _checkpoint_summary() -> dict:
    if not DRIVE_CKPT.is_file():
        return {"exists": False}
    blob = torch.load(DRIVE_CKPT, map_location="cpu", weights_only=False)
    keys = (
        "picture_parameters", "drive_parameters", "hidden", "depth", "heads",
        "fit_ade_m", "fit_fde_m", "best_step",
        "probe_train_ade_m", "probe_holdout_ade_m", "probe_holdout_fde_m", "probe_step",
        "baseline_holdout_ade_m", "baseline_holdout_fde_m",
        "navigation", "logs",
    )
    summary = {key: blob.get(key) for key in keys}
    summary["exists"] = True
    summary["train_index"] = list(TRAIN)
    summary["holdout_index"] = list(HOLDOUT)
    if isinstance(summary.get("logs"), list):
        summary["logs"] = [item[:8] for item in summary["logs"]]
    return summary


def _trip_catalog() -> list[dict]:
    path = ROOT / "outputs" / "trip_catalog.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _saved_eval() -> dict | None:
    if not EVAL_PATH.is_file():
        return None
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def state() -> dict:
    with _lock:
        job = {
            "running": _job["running"],
            "task": _job["task"],
            "title": _job["title"],
            "log": _job["log"][-8000:],
            "exit": _job["exit"],
        }
    return {
        "checkpoint": _checkpoint_summary(),
        "eval": _saved_eval(),
        "trips": _trip_catalog(),
        "media": {name: _file_info(path) for name, path in MEDIA.items()},
        "job": job,
        "live": session.snapshot(),
    }


@torch.no_grad()
def evaluate() -> dict:
    labels = torch.load(LABELS, map_location="cpu", weights_only=False)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    vision = cache["vision"].float()
    target = labels["waypoints"].float()
    gear = labels["gear"].long()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drive = load_drive(DRIVE_CKPT, device)
    out = drive(vision.to(device))
    pred = out.waypoints.cpu()
    step = (pred - target).norm(dim=-1)
    logits = out.gear_logits.argmax(-1).cpu()
    scenes = []
    for index in range(vision.shape[0]):
        speed, steer = controls_from_waypoints(pred[index:index + 1])
        true_speed, true_steer = controls_from_waypoints(target[index:index + 1])
        scenes.append({
            "index": index,
            "log": labels["logs"][index][:8],
            "holdout": index in HOLDOUT,
            "ade": float(step[index].mean()),
            "fde": float(step[index, -1]),
            "steps": [float(value) for value in step[index]],
            "gear": int(logits[index]),
            "gear_true": int(gear[index]),
            "speed": float(speed.reshape(-1)[0]),
            "steer_deg": float(steer.reshape(-1)[0]) * 180.0 / math.pi,
            "speed_true": float(true_speed.reshape(-1)[0]),
            "steer_true_deg": float(true_steer.reshape(-1)[0]) * 180.0 / math.pi,
            "pred": [[round(float(point[0]), 3), round(float(point[1]), 3)] for point in pred[index]],
            "truth": [[round(float(point[0]), 3), round(float(point[1]), 3)] for point in target[index]],
        })
    payload = {
        "ade": float(step.mean()),
        "fde": float(step[:, -1].mean()),
        "gear_correct": float((logits == gear).float().mean()),
        "device": device.type,
        "scenes": scenes,
    }
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _append_log(text: str):
    with _lock:
        _job["log"] = (_job["log"] + text)[-20000:]


def _watch(proc: subprocess.Popen):
    assert proc.stdout is not None
    for line in proc.stdout:
        _append_log(line)
    code = proc.wait()
    with _lock:
        _job["running"] = False
        _job["exit"] = code
        global _proc
        _proc = None
    _append_log(f"\n退出码 {code}\n")


def start_task(task: str) -> tuple[int, dict]:
    if task not in TASKS:
        return 400, {"error": "未知任务"}
    title, args = TASKS[task]
    with _lock:
        if _job["running"]:
            return 409, {"error": f"正在进行{_job['title']}"}
        python = _venv_python()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        proc = subprocess.Popen(
            [str(python), "-u", *args],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        global _proc
        _proc = proc
        _job.update(running=True, task=task, title=title, log=f"开始{title}\n", exit=None)
    threading.Thread(target=_watch, args=(proc,), daemon=True).start()
    return 200, {"ok": True, "title": title}


def _live_thread():
    try:
        session.run()
        code = 0
    except Exception:
        code = 1
        _append_log(traceback.format_exc())
    with _lock:
        _job["running"] = False
        _job["exit"] = code


def start_live() -> tuple[int, dict]:
    with _lock:
        if _job["running"]:
            return 409, {"error": f"正在进行{_job['title']}"}
        _job.update(running=True, task="cockpit", title="实车行驶", log="开始实车行驶\n", exit=None)
    threading.Thread(target=_live_thread, daemon=True).start()
    return 200, {"ok": True, "title": "实车行驶"}


def stop_task() -> dict:
    with _lock:
        proc = _proc
        task = _job["task"]
        running = _job["running"]
    if task == "cockpit" and running:
        session.stop()
        _append_log("\n已停止实车\n")
        return {"ok": True, "stopped": True}
    if not running or proc is None:
        return {"ok": True, "stopped": False}
    proc.terminate()
    _append_log("\n已请求停止\n")
    return {"ok": True, "stopped": True}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args):
        return

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/state":
            self._json(200, state())
            return
        if parsed.path == "/api/live":
            self._json(200, session.snapshot())
            return
        if parsed.path == "/api/live/frame":
            self._live_frame()
            return
        if parsed.path == "/api/live/stream":
            self._stream()
            return
        if parsed.path == "/media":
            name = parse_qs(parsed.query).get("name", [""])[0]
            path = MEDIA.get(name)
            if path is None or not path.is_file():
                self.send_error(404)
                return
            self._send_file(path)
            return
        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/eval":
                with _lock:
                    busy = _job["running"]
                if busy:
                    self._json(409, {"error": "演示正在占用显卡"})
                    return
                self._json(200, evaluate())
                return
            if parsed.path == "/api/run":
                payload = self._read_json()
                code, body = start_task(str(payload.get("task", "")))
                self._json(code, body)
                return
            if parsed.path == "/api/live/start":
                code, body = start_live()
                self._json(code, body)
                return
            if parsed.path == "/api/live/log":
                payload = self._read_json()
                session.set_clip(str(payload.get("log", "")))
                self._json(200, {"ok": True, "log": session.snapshot().get("log", "")})
                return
            if parsed.path == "/api/live/yaw":
                payload = self._read_json()
                if "yaw" in payload:
                    session.set_yaw(float(payload.get("yaw", 0.0)))
                if "pitch" in payload:
                    session.set_pitch(float(payload.get("pitch", 0.0)))
                snap = session.snapshot()
                self._json(200, {"ok": True, "yaw": snap.get("yaw", 0.0), "pitch": snap.get("pitch", 0.0)})
                return
            if parsed.path == "/api/live/pause":
                payload = self._read_json()
                session.set_paused(bool(payload.get("paused")))
                self._json(200, {"ok": True, "paused": session.snapshot().get("paused", False)})
                return
            if parsed.path == "/api/stop":
                self._json(200, stop_task())
                return
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": str(exc)})
            return
        self.send_error(404)

    def _live_frame(self):
        jpeg = session.frame()
        if not jpeg:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(jpeg)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = -1
        try:
            while True:
                seq, jpeg, running = session.wait(seq)
                if jpeg is None:
                    if not running and seq == 0:
                        continue
                    if not running:
                        break
                    continue
                chunk = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                self.wfile.write(chunk)
                self.wfile.flush()
                if not running:
                    break
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            return

    def _send_file(self, path: Path):
        size = path.stat().st_size
        suffix = path.suffix.lower()
        kind = "video/mp4" if suffix == ".mp4" else "image/png"
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if range_header and range_header.startswith("bytes="):
            spec = range_header[6:].split("-", 1)
            if spec[0]:
                start = int(spec[0])
            if len(spec) > 1 and spec[1]:
                end = int(spec[1])
            end = min(end, size - 1)
            if start > end or start < 0:
                self.send_error(416)
                return
            status = 206
        length = end - start + 1
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(length)
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description="Open the SanBengZi evaluation console")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((HOST, args.port), Handler)
    print(f"评估台 http://{HOST}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
