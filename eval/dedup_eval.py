"""Score a pothole map against field-verified ground truth.

  python eval/dedup_eval.py --pred potholes.geojson --truth truth.csv [--radius 5]

pred: GeoJSON FeatureCollection as returned by GET /api/potholes (Point features).
truth: CSV with columns lat,lon (one row per real, distinct defect, e.g. walked and
marked with a phone at the defect itself; see eval/README.md).

Predictions and truths are matched one-to-one with the Hungarian algorithm, only within
``radius`` metres. Reported: precision, recall, F1, duplicate rate (unmatched predictions
lying within ``radius`` of an already-matched truth, i.e. failed dedup), and localisation
error (mean / median / p90 metres) of the matched pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from pothole.geo.enu import haversine_m
from scipy.optimize import linear_sum_assignment


@dataclass
class Scores:
    n_pred: int
    n_truth: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    duplicate_rate: float
    err_mean_m: float | None
    err_median_m: float | None
    err_p90_m: float | None


def score(pred: list[tuple[float, float]], truth: list[tuple[float, float]], radius: float) -> Scores:
    P, T = len(pred), len(truth)
    big = 1e6
    cost = np.full((P, T), big)
    for i, (pl, po) in enumerate(pred):
        for j, (tl, to) in enumerate(truth):
            d = haversine_m(pl, po, tl, to)
            if d <= radius:
                cost[i, j] = d
    matched: list[tuple[int, int, float]] = []
    if P and T:
        rows, cols = linear_sum_assignment(cost)
        matched = [(int(r), int(c), float(cost[r, c])) for r, c in zip(rows, cols, strict=True) if cost[r, c] < big]
    tp = len(matched)
    fp, fn = P - tp, T - tp
    matched_pred = {r for r, _, _ in matched}
    dup = sum(1 for i in range(P) if i not in matched_pred and np.any(cost[i] < big))
    errs = np.array([d for _, _, d in matched])
    prec = tp / P if P else 0.0
    rec = tp / T if T else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return Scores(
        P, T, tp, fp, fn, round(prec, 4), round(rec, 4), round(f1, 4), round(dup / P, 4) if P else 0.0,
        round(float(errs.mean()), 3) if tp else None, round(float(np.median(errs)), 3) if tp else None,
        round(float(np.percentile(errs, 90)), 3) if tp else None,
    )


def load_pred(path: Path) -> list[tuple[float, float]]:
    fc = json.loads(path.read_text())
    return [(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0]) for f in fc["features"]]


def load_truth(path: Path) -> list[tuple[float, float]]:
    with open(path, newline="") as fh:
        return [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(fh)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--truth", required=True, type=Path)
    ap.add_argument("--radius", type=float, default=5.0)
    a = ap.parse_args()
    s = score(load_pred(a.pred), load_truth(a.truth), a.radius)
    print(json.dumps(asdict(s), indent=2))


if __name__ == "__main__":
    main()
