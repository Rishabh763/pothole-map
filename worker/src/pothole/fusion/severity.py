"""Severity score in [0, 1] and a low/medium/high label.

score = class_weight[cls] * (0.5 + 0.5 * area_term) * (0.7 + 0.3 * conf) * confirm_term
  area_term    = min(1, area_m2 / area_ref_m2)   (0.5 when the area is unknown)
  confirm_term = 0.85 for a single drive, 1.0 when seen on two or more drives
Weights and thresholds come from the ``severity`` config section; this is a heuristic to
rank complaints until depth/size ground truth from field visits is available to fit it.
"""

from __future__ import annotations

from pothole.config import SeverityCfg


def severity_score(
    cls: str, area_m2: float | None, conf: float, n_drives: int, cfg: SeverityCfg
) -> float:
    cw = cfg.class_weight.get(cls, 0.3)
    area_term = 0.5 if area_m2 is None else min(1.0, max(0.0, area_m2) / cfg.area_ref_m2)
    confirm = 1.0 if n_drives >= 2 else 0.85
    s = cw * (0.5 + 0.5 * area_term) * (0.7 + 0.3 * min(1.0, max(0.0, conf))) * confirm
    return round(min(1.0, s), 4)


def severity_label(score: float, cfg: SeverityCfg) -> str:
    if score >= cfg.thresholds.get("high", 0.7):
        return "high"
    if score >= cfg.thresholds.get("medium", 0.4):
        return "medium"
    return "low"
