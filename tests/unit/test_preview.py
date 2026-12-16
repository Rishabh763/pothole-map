import csv
import math

import pytest
from pothole.detect.mock import MockDetector
from pothole.geo.calibrate import from_fov
from pothole.geo.projection import CameraModel
from pothole.preview import horizon_row, run_preview
from pothole.privacy.blur import Anonymizer, MockBoxDetector
from pothole.synthetic import SyntheticDrive, synthetic_camera

from tests.conftest import requires_ffmpeg


def test_from_fov_intrinsics():
    d = from_fov(1920, 1080, 90.0)
    assert d["fx"] == pytest.approx(960.0) and d["fy"] == d["fx"]
    assert (d["cx"], d["cy"]) == (960.0, 540.0)
    with pytest.raises(ValueError):
        from_fov(1920, 1080, 5.0)


def test_horizon_row_matches_pitch():
    cam = CameraModel(1000, 1000, 960, 540, 1.2, math.atan(0.1), 1920, 1080)
    assert horizon_row(cam) == pytest.approx(440.0)


@requires_ffmpeg
def test_preview_writes_video_and_csv(tmp_path, settings):
    base = SyntheticDrive()
    drive = SyntheticDrive(potholes=[(*base.point_ahead(40, -0.8), 0.4)], seed=1)
    video, _ = drive.write(tmp_path, "d")
    res = run_preview(settings, video, tmp_path / "out", MockDetector(mode="blob"),
                      Anonymizer([MockBoxDetector()]), synthetic_camera())
    assert res.frames > 0 and res.detections["D40"] > 0
    assert res.video_path is not None and res.video_path.stat().st_size > 0
    assert res.csv_path is not None
    rows = list(csv.DictReader(res.csv_path.open()))
    assert len(rows) == res.detections["D40"]
    dists = [float(r["distance_m"]) for r in rows]
    assert all(0 < d < 45 for d in dists) and dists[0] > dists[-1]   # approaching the pothole
