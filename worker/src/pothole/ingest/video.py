"""Video metadata via ffprobe and sampled frame reading via OpenCV."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class VideoInfo:
    fps: float
    n_frames: int
    duration_s: float
    width: int
    height: int
    creation_time: datetime | None
    rotation: int = 0


def _parse_rate(rate: str | None) -> float | None:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        return float(Fraction(rate))
    except (ValueError, ZeroDivisionError):
        return None


def probe(path: str | Path) -> VideoInfo:
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe not found; install ffmpeg")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    v = next(s for s in data["streams"] if s.get("codec_type") == "video")
    # avg_frame_rate reflects the real cadence of variable-frame-rate phone video better
    fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate")) or 30.0
    duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0.0)
    n_frames = int(v.get("nb_frames") or round(duration * fps))
    tags = {**data.get("format", {}).get("tags", {}), **v.get("tags", {})}
    ct = tags.get("creation_time")
    creation = None
    if ct:
        try:
            creation = datetime.fromisoformat(ct.replace("Z", "+00:00")).astimezone(UTC)
        except ValueError:
            creation = None
    rotation = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if "rotate" in tags:
        rotation = int(tags["rotate"])
    return VideoInfo(fps, n_frames, duration, int(v["width"]), int(v["height"]), creation, rotation)


def sample_indices(n_frames: int, native_fps: float, sample_fps: float) -> list[int]:
    """Frame indices closest to a regular ``sample_fps`` grid (never above native fps)."""
    if n_frames <= 0:
        return []
    step = max(native_fps / max(sample_fps, 1e-6), 1.0)
    idx: list[int] = []
    k = 0
    while True:
        i = round(k * step)
        if i >= n_frames:
            break
        if not idx or i != idx[-1]:
            idx.append(i)
        k += 1
    return idx


def iter_frames(path: str | Path, indices: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_idx, BGR frame) for the requested sorted indices, decoding sequentially."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    wanted = iter(sorted(set(indices)))
    target = next(wanted, None)
    i = 0
    try:
        while target is not None:
            if i < target:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
            target = next(wanted, None)
    finally:
        cap.release()
