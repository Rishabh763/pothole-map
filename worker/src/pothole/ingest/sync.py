"""Synchronise sampled video frames with GPS.

frame_time = video_start + idx / fps. Position is linearly interpolated between the
bracketing fixes. Heading is the direction of travel derived from the fixes and smoothed
with a circular (sin/cos) mean over a ~3 s window, so it is stable through GPS jitter and
wraps correctly at 0/360 degrees. Frames are dropped when the vehicle is (almost) stopped,
when GPS is missing for longer than ``max_gps_gap_s`` around the frame, or when the frame
falls outside the GPS track.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from pothole.geo.enu import circular_mean_deg, haversine_m, initial_bearing_deg
from pothole.ingest.types import FramePose, GpsFix


@dataclass(frozen=True, slots=True)
class SyncParams:
    sample_fps: float = 5.0
    min_speed_kmh: float = 2.0
    max_gps_gap_s: float = 3.0
    heading_window_s: float = 3.0
    min_heading_move_m: float = 1.0


@dataclass(frozen=True, slots=True)
class _Seg:
    t_mid: float     # seconds since epoch of the segment midpoint
    bearing: float
    weight: float    # metres travelled: longer segments give more reliable bearings


def dedupe_fixes(fixes: Sequence[GpsFix]) -> list[GpsFix]:
    out: list[GpsFix] = []
    for f in sorted(fixes, key=lambda f: f.time):
        if out and f.time <= out[-1].time:
            continue
        out.append(f)
    return out


def _segments(fixes: Sequence[GpsFix], min_move_m: float) -> list[_Seg]:
    segs: list[_Seg] = []
    anchor = fixes[0] if fixes else None
    for f in fixes[1:]:
        assert anchor is not None
        d = haversine_m(anchor.lat, anchor.lon, f.lat, f.lon)
        if d < min_move_m:
            continue
        mid = anchor.time.timestamp() + (f.time.timestamp() - anchor.time.timestamp()) / 2
        segs.append(_Seg(mid, initial_bearing_deg(anchor.lat, anchor.lon, f.lat, f.lon), d))
        anchor = f
    return segs


def smoothed_heading(segs: Sequence[_Seg], t: float, window_s: float) -> float | None:
    if not segs:
        return None
    mids = [s.t_mid for s in segs]
    lo = bisect.bisect_left(mids, t - window_s / 2)
    hi = bisect.bisect_right(mids, t + window_s / 2)
    chosen = list(segs[lo:hi])
    if not chosen:  # fall back to the nearest segment
        j = min(range(len(segs)), key=lambda k: abs(segs[k].t_mid - t))
        chosen = [segs[j]]
    return circular_mean_deg([s.bearing for s in chosen], [s.weight for s in chosen])


def interpolate(fixes: Sequence[GpsFix], t: datetime) -> tuple[float, float, float, float] | None:
    """(lat, lon, speed_kmh, gap_s) at time t, or None outside the track."""
    times = [f.time for f in fixes]
    j = bisect.bisect_right(times, t)
    if j == 0 or j > len(fixes):
        return None
    if j == len(fixes):
        if times[-1] == t and len(fixes) >= 2:
            j = len(fixes) - 1
        else:
            return None
    a, b = fixes[j - 1], fixes[j]
    span = (b.time - a.time).total_seconds()
    if span <= 0:
        return None
    w = (t - a.time).total_seconds() / span
    lat = a.lat + w * (b.lat - a.lat)
    lon = a.lon + w * (b.lon - a.lon)
    speed = haversine_m(a.lat, a.lon, b.lat, b.lon) / span * 3.6
    return lat, lon, speed, span


def sync_frames(
    fixes: Sequence[GpsFix],
    video_start: datetime,
    native_fps: float,
    frame_indices: Sequence[int],
    params: SyncParams,
) -> tuple[list[FramePose], dict[str, int]]:
    """Return poses for usable frames plus counts of dropped frames by reason."""
    fixes = dedupe_fixes(fixes)
    dropped = {"no_gps": 0, "gps_gap": 0, "slow": 0, "no_heading": 0}
    if len(fixes) < 2:
        dropped["no_gps"] = len(frame_indices)
        return [], dropped
    segs = _segments(fixes, params.min_heading_move_m)
    poses: list[FramePose] = []
    for idx in frame_indices:
        vt = idx / native_fps
        t = video_start + timedelta(seconds=vt)
        res = interpolate(fixes, t)
        if res is None:
            dropped["no_gps"] += 1
            continue
        lat, lon, speed, gap = res
        if gap > params.max_gps_gap_s:
            dropped["gps_gap"] += 1
            continue
        if speed < params.min_speed_kmh:
            dropped["slow"] += 1
            continue
        heading = smoothed_heading(segs, t.timestamp(), params.heading_window_s)
        if heading is None:
            dropped["no_heading"] += 1
            continue
        poses.append(FramePose(idx, vt, t, lat, lon, heading, speed))
    return poses, dropped
