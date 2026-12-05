"""Detector protocol shared by all road-damage backends.

Classes follow the RDD2020/RDD2022 convention:
  D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

DamageClass = Literal["D00", "D10", "D20", "D40"]
DAMAGE_CLASSES: tuple[str, ...] = ("D00", "D10", "D20", "D40")


@dataclass(frozen=True, slots=True)
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    cls: str
    conf: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def filter_classes(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, class_names: list[str], keep: list[str]
) -> list[Detection]:
    """Map class indices to labels and drop hard-negative / unknown classes."""
    out: list[Detection] = []
    keep_set = set(keep)
    for b, s, c in zip(boxes, scores, class_ids, strict=True):
        ci = int(c)
        if ci < 0 or ci >= len(class_names):
            continue
        label = class_names[ci]
        if label not in keep_set:
            continue
        out.append(Detection((float(b[0]), float(b[1]), float(b[2]), float(b[3])), label, float(s)))
    return out
