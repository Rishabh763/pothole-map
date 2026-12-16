"""Quick look at what the detector sees in a video, without the database or the full stack.

``pothole preview VIDEO`` samples frames at ``ingest.sample_fps``, runs the configured
road-damage detector and the face/plate blur, and writes:

* ``<out>.mp4``: blurred frames with boxes, class, confidence and (when a device calibration
  exists) the estimated distance to each box, plus the horizon line implied by the
  calibrated pitch. A horizon line that doesn't sit on the road's vanishing point means
  ``pitch_rad`` (or ``--horizon-v`` in calibration) is off.
* ``<out>.csv``: one row per detection (frame, time, class, conf, box, distance).

Use it on the first minutes of a drive to choose ``detect.conf_threshold`` and to check the
mount before driving a full survey.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from pothole.config import Settings
from pothole.detect.base import Detection, Detector
from pothole.geo.projection import CameraModel, pixel_to_ground
from pothole.ingest.video import iter_frames, probe, sample_indices
from pothole.privacy.blur import Anonymizer

COLOURS = {"D00": (255, 191, 0), "D10": (0, 215, 255), "D20": (0, 140, 255), "D40": (0, 0, 255)}


@dataclass
class PreviewResult:
    frames: int = 0
    detections: Counter[str] = field(default_factory=Counter)
    frames_with_damage: int = 0
    video_path: Path | None = None
    csv_path: Path | None = None


def horizon_row(cam: CameraModel) -> float:
    """Image row where rays are parallel to the road (alpha = 0)."""
    return cam.cy - cam.fy * float(np.tan(cam.pitch_rad))


def annotate(
    frame: np.ndarray, dets: list[Detection], cam: CameraModel | None, min_alpha: float
) -> tuple[np.ndarray, list[float | None]]:
    out = frame
    h, w = out.shape[:2]
    lw = max(2, round(w / 640))
    fs = max(0.5, w / 1600)
    dists: list[float | None] = []
    if cam is not None:
        v = round(horizon_row(cam))
        if 0 <= v < h:
            cv2.line(out, (0, v), (w - 1, v), (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(out, "horizon (calibrated pitch)", (8, max(16, v - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs * 0.8, (0, 255, 0), 1, cv2.LINE_AA)
    for d in dets:
        x1, y1, x2, y2 = (round(c) for c in d.bbox_xyxy)
        dist = None
        if cam is not None:
            g = pixel_to_ground(cam, (x1 + x2) / 2, y2, min_alpha)
            dist = g[0] if g else None
        dists.append(dist)
        col = COLOURS.get(d.cls, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, lw)
        label = f"{d.cls} {d.conf:.2f}" + (f" {dist:.1f}m" if dist is not None else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), col, -1)
        cv2.putText(out, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return out, dists


def run_preview(
    settings: Settings,
    video: Path,
    out: Path,
    detector: Detector,
    anonymizer: Anonymizer,
    cam: CameraModel | None,
    start_s: float = 0.0,
    duration_s: float | None = None,
    max_width: int = 1280,
) -> PreviewResult:
    info = probe(video)
    fps = min(settings.ingest.sample_fps, info.fps)
    indices = sample_indices(info.n_frames, info.fps, fps)
    lo = start_s * info.fps
    hi = (start_s + duration_s) * info.fps if duration_s is not None else float("inf")
    indices = [i for i in indices if lo <= i < hi]
    out.parent.mkdir(parents=True, exist_ok=True)
    vpath, cpath = out.with_suffix(".mp4"), out.with_suffix(".csv")
    res = PreviewResult(video_path=vpath, csv_path=cpath)
    writer: cv2.VideoWriter | None = None
    scaled: CameraModel | None = None
    with cpath.open("w", newline="") as fh:
        rows = csv.writer(fh)
        rows.writerow(["frame", "t_s", "cls", "conf", "x1", "y1", "x2", "y2", "distance_m"])
        for idx, frame in iter_frames(video, indices):
            if cam is not None and scaled is None:
                scaled = cam.scaled_to(frame.shape[1], frame.shape[0])
            dets = detector.detect(frame)
            blurred, _ = anonymizer(frame)
            drawn, dists = annotate(blurred, dets, scaled, settings.geo.min_alpha_rad)
            t = idx / info.fps
            cv2.putText(drawn, f"t={t:6.1f}s", (8, drawn.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, drawn.shape[1] / 1600), (255, 255, 255), 1, cv2.LINE_AA)
            if drawn.shape[1] > max_width:
                s = max_width / drawn.shape[1]
                drawn = cv2.resize(drawn, (max_width, round(drawn.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
            if writer is None:
                writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter.fourcc(*"mp4v"), fps,
                                         (drawn.shape[1], drawn.shape[0]))
            writer.write(drawn)
            res.frames += 1
            res.frames_with_damage += bool(dets)
            for d, dist in zip(dets, dists, strict=True):
                res.detections[d.cls] += 1
                rows.writerow([idx, f"{t:.2f}", d.cls, f"{d.conf:.3f}", *(f"{c:.1f}" for c in d.bbox_xyxy),
                               "" if dist is None else f"{dist:.2f}"])
    if writer is not None:
        writer.release()
    return res
