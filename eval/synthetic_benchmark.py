"""Benchmark sync + tracking + geolocation + fusion on synthetic multi-drive scenarios.

  POTHOLE_TEST_DATABASE_URL=postgresql+psycopg://... python eval/synthetic_benchmark.py

For each GPS noise level, simulates ``--drives`` passes along the same road over
``--potholes`` defects at random positions (fixed seed), processes them with the real
pipeline (mock blob detector, PostGIS fusion) and scores the fused map with
eval/dedup_eval.py. This isolates the geometry/dedup stack from detector quality; it is a
sanity benchmark, not a substitute for field ground truth (see eval/README.md).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
from pathlib import Path

import yaml
from geoalchemy2.shape import to_shape
from pothole.cli import create_drive
from pothole.config import load_settings
from pothole.db.models import Pothole
from pothole.storage import make_storage
from pothole.synthetic import SyntheticDrive, synthetic_camera
from pothole.worker import Worker
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).parent))
from dedup_eval import score


def reset_db(url: str) -> sessionmaker:
    from alembic import command
    from alembic.config import Config

    eng = create_engine(url)
    with eng.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    root = Path(__file__).resolve().parents[1]
    cfg = Config(str(root / "worker" / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "worker" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")
    return sessionmaker(bind=eng, expire_on_commit=False)


def run(url: str, noise: float, n_drives: int, n_potholes: int, seed: int, tmp: Path) -> dict:
    c = synthetic_camera()
    dev = tmp / "device.yaml"
    dev.write_text(yaml.safe_dump({"image_width": c.image_width, "image_height": c.image_height, "fx": c.fx,
                                   "fy": c.fy, "cx": c.cx, "cy": c.cy, "camera_height_m": 1.25, "pitch_rad": 0.1}))
    st = load_settings(environ={
        "POTHOLE__DATABASE__URL": url, "POTHOLE__STORAGE__BACKEND": "local",
        "POTHOLE__STORAGE__LOCAL_ROOT": str(tmp / f"st{noise}"), "POTHOLE__DETECT__BACKEND": "mock",
        "POTHOLE__PRIVACY__FACE_DETECTOR": "mock", "POTHOLE__PRIVACY__PLATE_DETECTOR": "mock",
        "POTHOLE__GEO__SNAP__ENABLED": "false", "POTHOLE__GEO__DEVICE_CONFIG": str(dev),
        "POTHOLE__LOGGING__LEVEL": "WARNING",
    })
    factory = reset_db(url)
    storage = make_storage(st)
    rng = random.Random(seed)
    base = SyntheticDrive(duration_s=25.0)
    # potholes spaced >= 6 m apart along 40-190 m, lateral -1.5..1.5 m
    alongs = sorted(rng.sample(range(40, 190, 6), n_potholes))
    truth = [(*base.point_ahead(a + rng.uniform(-1, 1), rng.uniform(-1.5, 1.5)), rng.uniform(0.3, 0.6)) for a in alongs]
    w = Worker(st, factory, storage)
    for k in range(n_drives):
        d = SyntheticDrive(duration_s=25.0, potholes=truth, gps_noise_m=noise, seed=seed * 100 + k)
        v, g = d.write(tmp / f"n{noise}_{k}", "d")
        create_drive(factory, storage, v, g, None)
        while w.run_once():
            pass
    with factory() as s:
        pred = [(to_shape(p.geom).y, to_shape(p.geom).x) for p in s.query(Pothole).all()]
    sc = score(pred, [(t[0], t[1]) for t in truth], radius=5.0)
    return {"gps_noise_m": noise, **sc.__dict__}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", default="0,2,4")
    ap.add_argument("--drives", type=int, default=3)
    ap.add_argument("--potholes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    url = os.environ.get("POTHOLE_TEST_DATABASE_URL", "postgresql+psycopg://pothole:pothole@localhost:5432/pothole_test")
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for n in [float(x) for x in a.noise.split(",")]:
            rows.append(run(url, n, a.drives, a.potholes, a.seed, Path(td)))
    cols = ["gps_noise_m", "n_truth", "n_pred", "precision", "recall", "f1", "duplicate_rate", "err_median_m", "err_p90_m"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
