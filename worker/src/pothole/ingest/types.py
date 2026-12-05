from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class GpsFix:
    """One GPS sample. ``time`` is timezone-aware UTC; ``video_offset_s`` is set for SRT fixes."""

    time: datetime
    lat: float
    lon: float
    alt_m: float | None = None
    compass_deg: float | None = None   # device orientation from Open Camera, NOT travel heading
    hdop: float | None = None
    video_offset_s: float | None = None


@dataclass(frozen=True, slots=True)
class FramePose:
    """A sampled video frame with its interpolated pose."""

    frame_idx: int
    video_t: float          # seconds since video start
    time: datetime          # UTC
    lat: float
    lon: float
    heading_deg: float      # smoothed direction of travel, clockwise from north
    speed_kmh: float
