import math

import pytest
from pothole.geo.enu import EARTH_RADIUS_M, offset_latlon, to_enu
from pothole.geo.projection import (
    CameraModel,
    ground_to_pixel,
    pitch_from_horizon,
    pixel_to_ground,
    project_box,
    vehicle_to_enu,
)

CAM = CameraModel(fx=1000, fy=1000, cx=960, cy=540, camera_height_m=1.5, pitch_rad=0.1,
                  image_width=1920, image_height=1080)


def test_principal_point_ray():
    d, x = pixel_to_ground(CAM, 960, 540)
    assert d == pytest.approx(1.5 / math.tan(0.1))
    assert x == 0


def test_below_centre_and_lateral():
    v = 540 + 1000 * math.tan(0.2)          # ray 0.2 rad below optical axis -> alpha 0.3
    d, x = pixel_to_ground(CAM, 960 + 100, v)
    expected_d = 1.5 / math.tan(0.3)
    assert d == pytest.approx(expected_d)
    assert x == pytest.approx(expected_d * 100 / 1000)


def test_left_is_negative():
    _, x = pixel_to_ground(CAM, 860, 700)
    assert x < 0


def test_horizon_and_above_return_none():
    v_horizon = 540 - 1000 * math.tan(0.1)  # alpha == 0
    assert pixel_to_ground(CAM, 960, v_horizon) is None
    assert pixel_to_ground(CAM, 960, 100) is None
    assert pixel_to_ground(CAM, 960, v_horizon + 0.5, min_alpha=0.01) is None


def test_pitch_from_horizon_roundtrip():
    assert pitch_from_horizon(CAM, 540 - 1000 * math.tan(0.1)) == pytest.approx(0.1)


def test_ground_to_pixel_inverts():
    u, v = 1234.0, 800.0
    d, x = pixel_to_ground(CAM, u, v)
    uu, vv = ground_to_pixel(CAM, d, x)
    assert (uu, vv) == (pytest.approx(u), pytest.approx(v))


@pytest.mark.parametrize(
    "heading,fwd,right,east,north",
    [(0, 10, 0, 0, 10), (90, 10, 0, 10, 0), (90, 10, 2, 10, -2), (180, 5, 1, -1, -5), (270, 4, 0, -4, 0)],
)
def test_vehicle_to_enu(heading, fwd, right, east, north):
    e, n = vehicle_to_enu(fwd, right, heading)
    assert e == pytest.approx(east, abs=1e-9) and n == pytest.approx(north, abs=1e-9)


def test_offset_latlon_analytic():
    lat, lon = offset_latlon(19.0, 72.0, 100.0, 200.0)
    assert lat == pytest.approx(19.0 + math.degrees(200.0 / EARTH_RADIUS_M))
    assert lon == pytest.approx(72.0 + math.degrees(100.0 / (EARTH_RADIUS_M * math.cos(math.radians(19.0)))))
    e, n = to_enu(19.0, 72.0, lat, lon)
    assert (e, n) == (pytest.approx(100.0), pytest.approx(200.0))


def test_project_box_position_and_footprint():
    # box whose bottom edge sits 0.3 rad below the horizon (alpha = 0.3), centred, heading east
    v_bottom = 540 + 1000 * math.tan(0.2)
    v_top = 540 + 1000 * math.tan(0.15)     # alpha = 0.25
    box = (900.0, v_top, 1020.0, v_bottom)
    est = project_box(CAM, box, 19.0, 72.0, heading_deg=90.0)
    d = 1.5 / math.tan(0.3)
    assert est.forward_m == pytest.approx(d)
    assert est.right_m == pytest.approx(0.0, abs=1e-9)
    exp_lat, exp_lon = offset_latlon(19.0, 72.0, d, 0.0)
    assert est.lat == pytest.approx(exp_lat, abs=1e-12) and est.lon == pytest.approx(exp_lon, abs=1e-12)
    assert est.width_m == pytest.approx(d * 120 / 1000)
    length = 1.5 / math.tan(0.25) - d
    assert est.length_m == pytest.approx(length)
    assert est.area_m2 == pytest.approx(math.pi / 4 * est.width_m * length)


def test_project_box_rejects_far_and_above_horizon():
    assert project_box(CAM, (900, 300, 1000, 400), 19, 72, 0) is None
    v = 540 - 1000 * math.tan(0.1) + 3      # alpha ~ 0.003 -> ~500 m away
    assert project_box(CAM, (900, v - 5, 1000, v), 19, 72, 0, max_distance_m=30) is None


def test_scaled_intrinsics():
    c = CAM.scaled_to(960, 540)
    assert (c.fx, c.fy, c.cx, c.cy) == (500, 500, 480, 270)
    assert pixel_to_ground(c, 480, 270)[0] == pytest.approx(pixel_to_ground(CAM, 960, 540)[0])
