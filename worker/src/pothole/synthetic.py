"""Synthetic drives for tests, demos and evaluation: no real footage required.

Renders a flat bright road with dark elliptical "potholes" at known world coordinates as
seen from a camera (same pinhole model as ``geo.projection``), writes an MP4 via ffmpeg
and an Open Camera-style .srt (one entry per second, local IST wall time). With
``MockDetector(mode="blob")`` this exercises sync, tracking, geolocation, fusion and repair
tracking end to end with an exact ground truth.
"""

from __future__ import annotations

import math
import random
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from pothole.geo.enu import offset_latlon, to_enu
from pothole.geo.projection import CameraModel, enu_to_vehicle, ground_to_pixel

IST = ZoneInfo("Asia/Kolkata")
# Near IIT Bombay main gate, Powai (approximate, for synthetic data only)
POWAI = (19.1250, 72.9100)


def synthetic_camera(width: int = 640, height: int = 360) -> CameraModel:
    s = width / 1920
    return CameraModel(1450 * s, 1450 * s, width / 2, height / 2, 1.25, 0.10, width, height, "synthetic")


@dataclass
class SyntheticDrive:
    start_lat: float = POWAI[0]
    start_lon: float = POWAI[1]
    heading_deg: float = 30.0
    speed_mps: float = 8.0
    duration_s: float = 12.0
    fps: float = 10.0
    start_time: datetime = field(default_factory=lambda: datetime(2026, 7, 14, 8, 15, 0, tzinfo=IST))
    potholes: list[tuple[float, float, float]] = field(default_factory=list)  # lat, lon, radius_m
    gps_noise_m: float = 0.0
    seed: int = 0
    camera: CameraModel = field(default_factory=synthetic_camera)

    def pose_at(self, t: float) -> tuple[float, float]:
        d = self.speed_mps * t
        h = math.radians(self.heading_deg)
        return offset_latlon(self.start_lat, self.start_lon, d * math.sin(h), d * math.cos(h))

    def point_ahead(self, dist_m: float, right_m: float = 0.0) -> tuple[float, float]:
        h = math.radians(self.heading_deg)
        e = dist_m * math.sin(h) + right_m * math.cos(h)
        n = dist_m * math.cos(h) - right_m * math.sin(h)
        return offset_latlon(self.start_lat, self.start_lon, e, n)

    def render(self, t: float) -> np.ndarray:
        cam = self.camera
        img = np.full((cam.image_height, cam.image_width, 3), 200, np.uint8)
        horizon = int(max(0, min(cam.image_height, cam.cy - cam.fy * math.tan(cam.pitch_rad))))
        img[:horizon] = (235, 206, 135)  # sky
        lat, lon = self.pose_at(t)
        for plat, plon, r in self.potholes:
            e, n = to_enu(lat, lon, plat, plon)
            fwd, right = enu_to_vehicle(e, n, self.heading_deg)
            if fwd - r <= 0.5:
                continue
            pts = []
            for k in range(32):
                a = 2 * math.pi * k / 32
                px = ground_to_pixel(cam, fwd + r * math.cos(a), right + r * math.sin(a))
                if px is not None:
                    pts.append(px)
            if len(pts) >= 3:
                cv2.fillPoly(img, [np.round(np.array(pts)).astype(np.int32)], (25, 25, 25))
        return img

    def write(self, out_dir: Path, name: str = "drive") -> tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        video = out_dir / f"{name}.mp4"
        srt = out_dir / f"{name}.srt"
        self.write_video(video)
        self.write_srt(srt)
        return video, srt

    def write_video(self, path: Path) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required to write synthetic video")
        cam = self.camera
        n = round(self.duration_s * self.fps)
        ct = self.start_time.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{cam.image_width}x{cam.image_height}", "-r", str(self.fps), "-i", "-",
             "-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p", "-metadata", f"creation_time={ct}", str(path)],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        for i in range(n):
            proc.stdin.write(self.render(i / self.fps).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")

    def write_srt(self, path: Path) -> None:
        rng = random.Random(self.seed)
        lines = []
        for k in range(math.ceil(self.duration_s) + 1):
            lat, lon = self.pose_at(float(k))
            if self.gps_noise_m:
                lat, lon = offset_latlon(lat, lon, rng.gauss(0, self.gps_noise_m), rng.gauss(0, self.gps_noise_m))
            wall = self.start_time + timedelta(seconds=k)
            lines += [
                str(k + 1),
                _srt_ts(k),
                wall.strftime("%Y-%m-%d %H:%M:%S"),
                f"{lat:.5f}, {lon:.5f}, 14.2m, {round(self.heading_deg) % 360}°",
                "",
            ]
        path.write_text("\n".join(lines), encoding="utf-8")


def _srt_ts(k: int) -> str:
    h, m, s = k // 3600, (k // 60) % 60, k % 60
    return f"{h:02d}:{m:02d}:{s:02d},000 --> {h:02d}:{m:02d}:{s:02d},999"
