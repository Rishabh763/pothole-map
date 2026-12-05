"""Multi-object tracking with ByteTrack.

ByteTrack was removed from ``supervision`` (0.32 has no ``sv.ByteTrack``); Roboflow now ships
it in the ``trackers`` package as ``trackers.ByteTrackTracker``, which consumes and returns
``sv.Detections``.

Association uses DIoU by default (``track.iou``) with a negative ``minimum_iou_threshold``:
at 5 fps a pothole approaching the camera grows and moves down the frame quickly, and far
away its box is only a few pixels tall, so consecutive boxes often do not overlap at all
and plain IoU fragments the track. DIoU still scores close, non-overlapping boxes.

Each detection carries its index in ``data['det_idx']`` so we can map
tracker output (which may be reordered) back to our ``Detection`` objects.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import supervision as sv
import trackers
from trackers import ByteTrackTracker

from pothole.config import TrackCfg
from pothole.detect.base import DAMAGE_CLASSES, Detection

_IOU: dict[str, type[trackers.BaseIoU]] = {
    "iou": trackers.IoU, "giou": trackers.GIoU, "diou": trackers.DIoU, "ciou": trackers.CIoU,
}


class DamageTracker:
    def __init__(self, cfg: TrackCfg, frame_rate: float) -> None:
        self._t = ByteTrackTracker(
            lost_track_buffer=cfg.lost_track_buffer,
            frame_rate=frame_rate,
            track_activation_threshold=cfg.track_activation_threshold,
            minimum_consecutive_frames=cfg.minimum_consecutive_frames,
            minimum_iou_threshold=cfg.minimum_iou_threshold,
            high_conf_det_threshold=cfg.high_conf_det_threshold,
            iou=_IOU[cfg.iou](),  # type: ignore[abstract]
        )

    def update(self, dets: Sequence[Detection], timestamp: float | None = None) -> list[tuple[int, Detection]]:
        """Return (track_id, detection) for detections assigned to a confirmed track."""
        if dets:
            svd = sv.Detections(
                xyxy=np.array([d.bbox_xyxy for d in dets], dtype=np.float32),
                confidence=np.array([d.conf for d in dets], dtype=np.float32),
                class_id=np.array([DAMAGE_CLASSES.index(d.cls) if d.cls in DAMAGE_CLASSES else -1 for d in dets]),
                data={"det_idx": np.arange(len(dets))},
            )
        else:
            svd = sv.Detections.empty()
            svd.data = {"det_idx": np.zeros((0,), dtype=int)}
        out = self._t.update(svd, timestamp=timestamp)
        if len(out) == 0 or out.tracker_id is None:
            return []
        idxs = out.data.get("det_idx")
        if idxs is None:
            return []
        return [(int(tid), dets[int(i)]) for tid, i in zip(out.tracker_id, idxs, strict=True) if tid >= 0]
