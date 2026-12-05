"""Checkerboard intrinsic calibration (OpenCV) -> configs/device.yaml.

Usage:
  python -m pothole.geo.calibrate --images 'calib/*.jpg' --pattern 9x6 --square-mm 25 \
      --height-m 1.25 --pitch-rad 0.10 --out configs/device.yaml
  # or estimate pitch from the image row of the horizon / road vanishing point:
  python -m pothole.geo.calibrate ... --horizon-v 470

Shoot 15-30 photos of a printed checkerboard at the same resolution/zoom you record video
at (video mode often crops the sensor: calibrate from video frames if unsure). ``--pattern``
counts inner corners (columns x rows).
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def calibrate(
    image_paths: list[str], pattern: tuple[int, int], square_m: float
) -> dict[str, Any]:
    cols, rows = pattern
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    used = 0
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = gray.shape[::-1]
        elif gray.shape[::-1] != size:
            raise ValueError(f"{p}: all images must share one resolution")
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_pts.append(objp)
        img_pts.append(corners)
        used += 1
    if used < 3 or size is None:
        raise ValueError(f"checkerboard found in only {used} images; need at least 3 (ideally 15+)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return {
        "image_width": int(size[0]),
        "image_height": int(size[1]),
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "dist_coeffs": [float(x) for x in np.ravel(dist)],
        "calibration_rms": float(rms),
        "n_images": used,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="glob of checkerboard images")
    ap.add_argument("--pattern", default="9x6", help="inner corners, COLSxROWS")
    ap.add_argument("--square-mm", type=float, required=True)
    ap.add_argument("--height-m", type=float, default=1.25, help="camera height above road")
    ap.add_argument("--pitch-rad", type=float, default=None)
    ap.add_argument("--horizon-v", type=float, default=None, help="image row of the horizon")
    ap.add_argument("--device-id", default="phone")
    ap.add_argument("--out", default="configs/device.yaml")
    a = ap.parse_args(argv)
    cols, rows = (int(x) for x in a.pattern.lower().split("x"))
    paths = sorted(glob.glob(a.images))
    res = calibrate(paths, (cols, rows), a.square_mm / 1000.0)
    pitch = a.pitch_rad
    if pitch is None and a.horizon_v is not None:
        pitch = -math.atan((a.horizon_v - res["cy"]) / res["fy"])
    res.update(device_id=a.device_id, camera_height_m=a.height_m, pitch_rad=pitch if pitch is not None else 0.1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(yaml.safe_dump(res, sort_keys=False))
    print(f"wrote {a.out}: rms={res['calibration_rms']:.3f}px from {res['n_images']} images")


if __name__ == "__main__":
    main()
