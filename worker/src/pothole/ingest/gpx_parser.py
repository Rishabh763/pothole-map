"""GPX track parsing (fallback when the video has no GPS subtitles), via gpxpy."""

from __future__ import annotations

from datetime import UTC
from pathlib import Path
from typing import Any

import gpxpy

from pothole.ingest.types import GpsFix


def parse_gpx_text(text: str, max_hdop: float | None = None) -> list[GpsFix]:
    gpx = gpxpy.parse(text)
    fixes: list[GpsFix] = []
    points: list[Any] = [p for t in gpx.tracks for s in t.segments for p in s.points]
    if not points:  # some loggers write routes or bare waypoints
        points = [p for r in gpx.routes for p in r.points] + list(gpx.waypoints)
    for p in points:
        if p.time is None:
            continue
        if max_hdop is not None and p.horizontal_dilution is not None and p.horizontal_dilution > max_hdop:
            continue
        t = p.time if p.time.tzinfo else p.time.replace(tzinfo=UTC)
        fixes.append(
            GpsFix(
                time=t.astimezone(UTC),
                lat=float(p.latitude),
                lon=float(p.longitude),
                alt_m=float(p.elevation) if p.elevation is not None else None,
                hdop=float(p.horizontal_dilution) if p.horizontal_dilution is not None else None,
            )
        )
    fixes.sort(key=lambda f: f.time)
    return fixes


def parse_gpx(path: str | Path, max_hdop: float | None = None) -> list[GpsFix]:
    return parse_gpx_text(Path(path).read_text(encoding="utf-8"), max_hdop)
