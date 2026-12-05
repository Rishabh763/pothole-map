"""Flat ground-plane projection from image pixels to world coordinates.

Camera model: pinhole with intrinsics (fx, fy, cx, cy), mounted ``h`` metres above a flat
road, pitched down by ``theta`` radians, with zero roll, looking along the direction of
travel. For a pixel (u, v) (we use the bottom-centre of a detection box, the point where
the defect touches the road nearest the camera):

    alpha = theta + atan((v - cy) / fy)       angle of the ray below the horizon
    alpha <= eps                               -> None (ray at/above the horizon)
    d     = h / tan(alpha)                     forward ground distance
    x     = d * (u - cx) / fx                  lateral offset, positive to the right

(forward d, right x) is rotated by the vehicle heading (clockwise from north) into
east/north metres and added to the camera position with a local ENU tangent plane.
The lateral formula is the standard small-pitch approximation; ``exact_lateral=True``
uses the depth along the optical axis instead (difference < 1% for pitch < 0.15 rad).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from pothole.geo.enu import offset_latlon


@dataclass(frozen=True, slots=True)
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    camera_height_m: float
    pitch_rad: float
    image_width: int
    image_height: int
    device_id: str = "unknown"

    @classmethod
    def from_yaml(cls, path: str | Path) -> CameraModel:
        d = yaml.safe_load(Path(path).read_text())
        return cls(
            fx=float(d["fx"]), fy=float(d["fy"]), cx=float(d["cx"]), cy=float(d["cy"]),
            camera_height_m=float(d["camera_height_m"]), pitch_rad=float(d["pitch_rad"]),
            image_width=int(d["image_width"]), image_height=int(d["image_height"]),
            device_id=str(d.get("device_id", "unknown")),
        )

    def scaled_to(self, width: int, height: int) -> CameraModel:
        """Intrinsics for frames decoded at a different resolution than calibration."""
        if (width, height) == (self.image_width, self.image_height):
            return self
        sx, sy = width / self.image_width, height / self.image_height
        return replace(
            self, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy,
            image_width=width, image_height=height,
        )


def pixel_to_ground(
    cam: CameraModel, u: float, v: float, min_alpha: float = 1e-3, exact_lateral: bool = False
) -> tuple[float, float] | None:
    """Return (forward_m, right_m) of the ground point seen at pixel (u, v), or None."""
    alpha = cam.pitch_rad + math.atan((v - cam.cy) / cam.fy)
    if alpha <= min_alpha:
        return None
    d = cam.camera_height_m / math.tan(alpha)
    if exact_lateral:
        # depth of the ground point along the optical axis
        z = d * math.cos(cam.pitch_rad) + cam.camera_height_m * math.sin(cam.pitch_rad)
        x = z * (u - cam.cx) / cam.fx
    else:
        x = d * (u - cam.cx) / cam.fx
    return d, x


def ground_to_pixel(cam: CameraModel, forward_m: float, right_m: float) -> tuple[float, float] | None:
    """Inverse of ``pixel_to_ground`` (approximate-lateral model). None if behind the camera."""
    if forward_m <= 0:
        return None
    alpha = math.atan2(cam.camera_height_m, forward_m)
    angle = alpha - cam.pitch_rad
    if abs(angle) >= math.pi / 2:
        return None
    v = cam.cy + cam.fy * math.tan(angle)
    u = cam.cx + right_m * cam.fx / forward_m
    return u, v


def vehicle_to_enu(forward_m: float, right_m: float, heading_deg: float) -> tuple[float, float]:
    """Rotate vehicle-frame (forward, right) into (east, north) for a heading clockwise from north."""
    hd = math.radians(heading_deg)
    east = forward_m * math.sin(hd) + right_m * math.cos(hd)
    north = forward_m * math.cos(hd) - right_m * math.sin(hd)
    return east, north


def enu_to_vehicle(east_m: float, north_m: float, heading_deg: float) -> tuple[float, float]:
    hd = math.radians(heading_deg)
    forward = east_m * math.sin(hd) + north_m * math.cos(hd)
    right = east_m * math.cos(hd) - north_m * math.sin(hd)
    return forward, right


@dataclass(frozen=True, slots=True)
class GroundEstimate:
    lat: float
    lon: float
    forward_m: float
    right_m: float
    distance_m: float
    width_m: float | None
    length_m: float | None
    area_m2: float | None


def project_box(
    cam: CameraModel,
    bbox_xyxy: tuple[float, float, float, float],
    cam_lat: float,
    cam_lon: float,
    heading_deg: float,
    min_alpha: float = 1e-3,
    max_distance_m: float | None = None,
) -> GroundEstimate | None:
    """Geolocate a detection box and estimate its ground footprint.

    Position: bottom-centre pixel. Width: distance between the projected bottom corners.
    Length: forward distance between the projected top-centre and bottom-centre (None if the
    top edge is at/above the horizon). Area: ellipse inscribed in width x length.
    """
    x1, y1, x2, y2 = bbox_xyxy
    uc = (x1 + x2) / 2
    base = pixel_to_ground(cam, uc, y2, min_alpha)
    if base is None:
        return None
    d, x = base
    if max_distance_m is not None and d > max_distance_m:
        return None
    left = pixel_to_ground(cam, x1, y2, min_alpha)
    right = pixel_to_ground(cam, x2, y2, min_alpha)
    width = abs(right[1] - left[1]) if left and right else None
    top = pixel_to_ground(cam, uc, y1, min_alpha)
    length = (top[0] - d) if top and top[0] > d else None
    area = math.pi / 4 * width * length if width is not None and length is not None else None
    east, north = vehicle_to_enu(d, x, heading_deg)
    lat, lon = offset_latlon(cam_lat, cam_lon, east, north)
    return GroundEstimate(lat, lon, d, x, math.hypot(d, x), width, length, area)


def pitch_from_horizon(cam: CameraModel, v_horizon: float) -> float:
    """Pitch implied by the image row of the horizon / vanishing point (alpha = 0 there)."""
    return -math.atan((v_horizon - cam.cy) / cam.fy)
