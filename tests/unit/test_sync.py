from datetime import UTC, datetime, timedelta

import pytest
from pothole.geo.enu import offset_latlon
from pothole.ingest.sync import SyncParams, interpolate, sync_frames
from pothole.ingest.types import GpsFix

T0 = datetime(2026, 7, 14, 2, 45, 0, tzinfo=UTC)


def track(heading_deg_fn, speed_mps=10.0, n=10, lat=19.13, lon=72.91):
    import math

    fixes, la, lo = [], lat, lon
    for k in range(n):
        fixes.append(GpsFix(T0 + timedelta(seconds=k), la, lo))
        h = math.radians(heading_deg_fn(k))
        la, lo = offset_latlon(la, lo, speed_mps * math.sin(h), speed_mps * math.cos(h))
    return fixes


def test_interpolation_linear_midpoint():
    fixes = [GpsFix(T0, 19.0, 72.0), GpsFix(T0 + timedelta(seconds=2), 19.002, 72.004)]
    lat, lon, speed, gap = interpolate(fixes, T0 + timedelta(seconds=0.5))
    assert lat == pytest.approx(19.0005) and lon == pytest.approx(72.001)
    assert gap == 2.0 and speed > 100
    assert interpolate(fixes, T0 - timedelta(seconds=1)) is None
    assert interpolate(fixes, T0 + timedelta(seconds=3)) is None


def test_frame_time_and_heading():
    fixes = track(lambda k: 45.0)
    poses, _dropped = sync_frames(fixes, T0, 30.0, [0, 30, 45, 150], SyncParams(heading_window_s=3))
    assert [p.frame_idx for p in poses] == [0, 30, 45, 150]
    assert poses[2].time == T0 + timedelta(seconds=1.5)
    for p in poses:
        assert p.heading_deg == pytest.approx(45.0, abs=0.2)
        assert p.speed_kmh == pytest.approx(36.0, rel=0.01)


def test_heading_wraps_around_north():
    # alternating 358 / 2 degrees must average to ~0, not 180
    fixes = track(lambda k: 358.0 if k % 2 else 2.0)
    poses, _ = sync_frames(fixes, T0, 10.0, [40], SyncParams(heading_window_s=3))
    h = poses[0].heading_deg
    assert min(h, 360 - h) < 1.0


def test_drops_slow_and_gaps_and_outside():
    fixes = [GpsFix(T0, 19.0, 72.0), GpsFix(T0 + timedelta(seconds=1), 19.0, 72.0000001),
             GpsFix(T0 + timedelta(seconds=2), 19.0001, 72.0),
             GpsFix(T0 + timedelta(seconds=10), 19.001, 72.0)]
    poses, dropped = sync_frames(fixes, T0, 10.0, [5, 15, 50, 200], SyncParams(max_gps_gap_s=3.0))
    assert [p.frame_idx for p in poses] == [15]          # 11 m between fixes 1 and 2 -> 40 km/h
    assert dropped == {"no_gps": 1, "gps_gap": 1, "slow": 1, "no_heading": 0}


def test_needs_two_fixes():
    poses, dropped = sync_frames([GpsFix(T0, 19.0, 72.0)], T0, 30.0, [0, 1], SyncParams())
    assert poses == [] and dropped["no_gps"] == 2
