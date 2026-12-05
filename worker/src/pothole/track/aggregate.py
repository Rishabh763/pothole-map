"""Aggregate per-frame tracked detections into one summary per track.

Per track: max confidence, majority class (confidence-weighted), the best frame (largest
box area, kept for the photo), and the nearest observation (largest bbox bottom y, i.e.
closest to the camera, used for geolocation because ground-plane projection error grows
with distance). Only the current best frame of each live track is held in memory.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from pothole.detect.base import Detection
from pothole.ingest.types import FramePose


@dataclass(slots=True)
class TrackObs:
    frame_idx: int
    pose: FramePose
    det: Detection


@dataclass(slots=True)
class TrackState:
    track_id: int
    obs: list[TrackObs] = field(default_factory=list)
    best: TrackObs | None = None
    best_frame: np.ndarray | None = None
    nearest: TrackObs | None = None


@dataclass(slots=True)
class TrackSummary:
    track_id: int
    cls: str
    max_conf: float
    n_frames: int
    best: TrackObs
    best_frame: np.ndarray        # full frame (unblurred, in memory only)
    nearest: TrackObs
    class_votes: dict[str, float]
    t_start: datetime
    t_end: datetime


class TrackAggregator:
    def __init__(self) -> None:
        self.tracks: dict[int, TrackState] = {}

    def add(self, track_id: int, det: Detection, pose: FramePose, frame: np.ndarray) -> None:
        st = self.tracks.setdefault(track_id, TrackState(track_id))
        o = TrackObs(pose.frame_idx, pose, det)
        st.obs.append(o)
        if st.best is None or det.area > st.best.det.area:
            st.best, st.best_frame = o, frame.copy()
        if st.nearest is None or det.bbox_xyxy[3] > st.nearest.det.bbox_xyxy[3]:
            st.nearest = o

    def summarize(self, min_frames: int = 2) -> list[TrackSummary]:
        out: list[TrackSummary] = []
        for st in self.tracks.values():
            if len(st.obs) < min_frames or st.best is None or st.nearest is None or st.best_frame is None:
                continue
            votes: dict[str, float] = defaultdict(float)
            for o in st.obs:
                votes[o.det.cls] += o.det.conf
            counts = Counter(o.det.cls for o in st.obs)
            cls = max(votes, key=lambda c: (counts[c], votes[c]))
            out.append(
                TrackSummary(
                    track_id=st.track_id,
                    cls=cls,
                    max_conf=max(o.det.conf for o in st.obs),
                    n_frames=len(st.obs),
                    best=st.best,
                    best_frame=st.best_frame,
                    nearest=st.nearest,
                    class_votes=dict(votes),
                    t_start=min(o.pose.time for o in st.obs),
                    t_end=max(o.pose.time for o in st.obs),
                )
            )
        return sorted(out, key=lambda s: s.track_id)


def crop_with_padding(frame: np.ndarray, bbox: tuple[float, float, float, float], pad_frac: float) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    xa, ya = int(max(0, x1 - pad_frac * bw)), int(max(0, y1 - pad_frac * bh))
    xb, yb = int(min(w, x2 + pad_frac * bw)), int(min(h, y2 + pad_frac * bh))
    return frame[ya:max(yb, ya + 1), xa:max(xb, xa + 1)].copy()


def context_image(frame: np.ndarray, bbox: tuple[float, float, float, float], max_width: int) -> np.ndarray:
    img = frame.copy()
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), max(2, img.shape[1] // 400))
    if img.shape[1] > max_width:
        s = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


def encode_jpeg(img: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()
