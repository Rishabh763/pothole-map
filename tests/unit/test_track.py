from datetime import UTC, datetime, timedelta

import numpy as np
from pothole.config import TrackCfg
from pothole.detect.base import Detection
from pothole.ingest.types import FramePose
from pothole.track.aggregate import TrackAggregator, crop_with_padding
from pothole.track.tracker import DamageTracker

T0 = datetime(2026, 7, 14, tzinfo=UTC)


def pose(i):
    return FramePose(i, i / 5, T0 + timedelta(seconds=i / 5), 19.0, 72.0, 0.0, 30.0)


def test_bytetrack_keeps_identity_and_aggregate():
    tr = DamageTracker(TrackCfg(), frame_rate=5)
    agg = TrackAggregator()
    frame = np.zeros((360, 640, 3), np.uint8)
    for i in range(8):
        y = 150 + i * 20      # approaching: moves down and grows
        dets = [Detection((300 - i * 2, y, 340 + i * 2, y + 10 + i * 3), "D40" if i != 3 else "D20", 0.6 + i * 0.03),
                Detection((50, 300, 90, 330), "D00", 0.55)]
        for tid, det in tr.update(dets, timestamp=i / 5):
            agg.add(tid, det, pose(i), frame)
    s = agg.summarize(min_frames=2)
    assert len(s) == 2
    moving = max(s, key=lambda t: t.n_frames if t.cls == "D40" else 0)
    assert moving.cls == "D40"                       # majority class despite one D20 frame
    assert moving.max_conf == max(0.6 + i * 0.03 for i in range(8) if i >= 1) or moving.max_conf > 0.8
    assert moving.nearest.det.bbox_xyxy[3] == max(o.det.bbox_xyxy[3] for o in agg.tracks[moving.track_id].obs)
    assert moving.best.det.area == max(o.det.area for o in agg.tracks[moving.track_id].obs)
    assert moving.t_start < moving.t_end


def test_crop_with_padding_clips():
    img = np.zeros((100, 100, 3), np.uint8)
    assert crop_with_padding(img, (90, 90, 100, 100), 0.5).shape == (15, 15, 3)
