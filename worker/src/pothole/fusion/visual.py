"""Cheap appearance descriptors for matching the same defect across frames/drives.

Perceptual hash (imagehash.phash, 64 bit) captures shape/texture; an HSV histogram captures
tone. Both are robust to small scale changes and JPEG noise, need no GPU, and are stored in
the DB. Swap in a learned embedding later by keeping the ``similarity`` contract (0..1).
"""

from __future__ import annotations

import cv2
import imagehash
import numpy as np
from PIL import Image

HIST_BINS = (8, 4, 4)


def phash_hex(crop_bgr: np.ndarray) -> str:
    img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    return str(imagehash.phash(img))


def hsv_hist(crop_bgr: np.ndarray) -> list[float]:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256]).ravel()
    s = float(h.sum())
    return (h / s).astype(float).tolist() if s > 0 else h.astype(float).tolist()


def phash_similarity(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    ha, hb = imagehash.hex_to_hash(a), imagehash.hex_to_hash(b)
    return 1.0 - (ha - hb) / float(ha.hash.size)


def hist_similarity(a: list[float] | None, b: list[float] | None) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    # Bhattacharyya coefficient of two normalised histograms
    return float(np.sum(np.sqrt(np.asarray(a) * np.asarray(b))))


def similarity(
    phash_a: str | None, hist_a: list[float] | None, phash_b: str | None, hist_b: list[float] | None
) -> float | None:
    parts = [s for s in (phash_similarity(phash_a, phash_b), hist_similarity(hist_a, hist_b)) if s is not None]
    return sum(parts) / len(parts) if parts else None
