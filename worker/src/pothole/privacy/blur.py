"""Blur faces and licence plates before any image leaves worker memory.

Detectors are pluggable (``BoxDetector`` protocol). Shipped implementations:

* ``YuNetFaceDetector``: OpenCV's ``cv2.FaceDetectorYN`` with the YuNet ONNX model from
  the OpenCV model zoo (``face_detection_yunet_2023mar.onnx``, MIT licence).
* ``OnnxPlateDetector``: any single-class YOLO detection model exported to ONNX by
  Ultralytics (raw ``(1, 4+nc, N)`` output or ``nms=True`` ``(1, N, 6)`` output). No plate
  model is bundled; see PRIVACY.md for how to obtain/train one.
* ``MockBoxDetector`` / ``NullDetector`` for tests.

With ``privacy.fail_closed`` (default) a missing model raises instead of silently storing
unblurred images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from pothole.config import PrivacyCfg, Settings
from pothole.logging import get_logger

log = get_logger(__name__)

Box = tuple[float, float, float, float, float]  # x1, y1, x2, y2, score


class BoxDetector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> list[Box]: ...


class NullDetector:
    name = "none"

    def detect(self, frame: np.ndarray) -> list[Box]:
        return []


@dataclass
class MockBoxDetector:
    """Returns fixed boxes (pixel xyxy) regardless of input; for tests."""

    boxes: Sequence[Box] = ()
    name: str = "mock"

    def detect(self, frame: np.ndarray) -> list[Box]:
        return list(self.boxes)


class YuNetFaceDetector:
    name = "yunet"

    def __init__(self, model_path: str | Path, score_threshold: float = 0.6) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"YuNet model not found at {model_path}; run scripts/download_models.sh")
        self._det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, frame: np.ndarray) -> list[Box]:
        h, w = frame.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(frame)
        if faces is None:
            return []
        return [(float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3]), float(f[-1])) for f in faces]


class OnnxPlateDetector:
    name = "onnx-plate"

    def __init__(self, model_path: str | Path, imgsz: int = 640, conf: float = 0.3) -> None:
        from pothole.detect.yolo import OnnxYoloRunner

        if not Path(model_path).exists():
            raise FileNotFoundError(f"plate model not found at {model_path}; see PRIVACY.md")
        self._runner = OnnxYoloRunner(model_path, imgsz=imgsz, conf=conf, iou=0.45)

    def detect(self, frame: np.ndarray) -> list[Box]:
        boxes, scores, _ = self._runner(frame)
        return [(*map(float, b), float(s)) for b, s in zip(boxes, scores, strict=True)]  # type: ignore[misc]


def blur_regions(
    frame: np.ndarray, boxes: Sequence[Box], kernel_frac: float = 0.5, pad_frac: float = 0.15
) -> np.ndarray:
    """Return a copy with each (padded) box replaced by a strong Gaussian blur."""
    out = frame.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2, _ in boxes:
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        xa = int(max(0, np.floor(x1 - pad_frac * bw)))
        ya = int(max(0, np.floor(y1 - pad_frac * bh)))
        xb = int(min(w, np.ceil(x2 + pad_frac * bw)))
        yb = int(min(h, np.ceil(y2 + pad_frac * bh)))
        if xb <= xa or yb <= ya:
            continue
        roi = out[ya:yb, xa:xb]
        k = int(max(3, kernel_frac * max(xb - xa, yb - ya))) | 1
        out[ya:yb, xa:xb] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


class Anonymizer:
    """Runs every configured detector and blurs the union of their boxes."""

    def __init__(self, detectors: Sequence[BoxDetector], kernel_frac: float = 0.5, pad_frac: float = 0.15):
        self.detectors = list(detectors)
        self.kernel_frac = kernel_frac
        self.pad_frac = pad_frac

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        boxes: list[Box] = []
        for d in self.detectors:
            boxes.extend(d.detect(frame))
        return blur_regions(frame, boxes, self.kernel_frac, self.pad_frac), len(boxes)


def _build_one(kind: str, cfg: PrivacyCfg, settings: Settings, role: str) -> BoxDetector:
    try:
        if kind == "none":
            log.warning("privacy_detector_disabled", role=role)
            return NullDetector()
        if kind == "mock":
            return MockBoxDetector()
        if kind == "yunet":
            return YuNetFaceDetector(settings.resolve_path(cfg.yunet_model), cfg.face_score_threshold)  # type: ignore[arg-type]
        if kind == "onnx":
            return OnnxPlateDetector(
                settings.resolve_path(cfg.plate_model), cfg.plate_input_size, cfg.plate_score_threshold  # type: ignore[arg-type]
            )
    except FileNotFoundError:
        if cfg.fail_closed:
            raise
        log.error("privacy_model_missing_fail_open", role=role, kind=kind)
        return NullDetector()
    raise ValueError(f"unknown {role} detector {kind!r}")


def build_anonymizer(settings: Settings) -> Anonymizer:
    cfg = settings.privacy
    dets = [
        _build_one(cfg.face_detector, cfg, settings, "face"),
        _build_one(cfg.plate_detector, cfg, settings, "plate"),
    ]
    return Anonymizer(dets, cfg.blur_kernel_frac, cfg.box_padding_frac)
