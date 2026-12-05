"""Deterministic detector for tests and demos (no model weights needed).

* ``fixed``: always returns the configured boxes.
* ``blob``: finds dark blobs on a bright background (the synthetic drives in
  ``scripts/make_synthetic_drive.py`` paint potholes as dark ellipses), so detections come
  from real pixels and exercise tracking, geolocation and fusion end to end.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from pothole.detect.base import Detection


class MockDetector:
    name = "mock"

    def __init__(
        self, mode: str = "blob", cls: str = "D40", fixed_boxes: Sequence[Sequence[float]] = (),
        dark_threshold: int = 60, min_area_px: int = 30,
    ) -> None:
        if mode not in ("blob", "fixed"):
            raise ValueError(f"unknown mock mode {mode!r}")
        self.mode, self.cls = mode, cls
        self.fixed = [tuple(map(float, b[:4])) for b in fixed_boxes]
        self.fixed_conf = [float(b[4]) if len(b) > 4 else 0.9 for b in fixed_boxes]
        self.dark_threshold, self.min_area_px = dark_threshold, min_area_px

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.mode == "fixed":
            return [Detection(b, self.cls, c) for b, c in zip(self.fixed, self.fixed_conf, strict=True)]  # type: ignore[arg-type]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        mask = (gray < self.dark_threshold).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dets = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area_px:
                continue
            conf = float(min(0.99, 0.5 + area / 5000.0))
            dets.append(Detection((float(x), float(y), float(x + w), float(y + h)), self.cls, conf))
        return dets
