"""Synthetic multi-drive scenario: geolocation accuracy, cross-drive dedup, repair tracking, reports."""

from pathlib import Path

import pytest
import yaml
from geoalchemy2.shape import to_shape
from pothole import queue
from pothole.cli import create_drive
from pothole.db.models import Drive, Observation, Pothole, PotholeEvent, Report
from pothole.geo.enu import haversine_m
from pothole.storage import make_storage
from pothole.synthetic import SyntheticDrive, synthetic_camera
from pothole.worker import Worker

from tests.conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def _device_yaml(tmp_path: Path) -> Path:
    c = synthetic_camera()
    p = tmp_path / "device.yaml"
    p.write_text(yaml.safe_dump({
        "device_id": "synthetic", "image_width": c.image_width, "image_height": c.image_height,
        "fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy, "camera_height_m": c.camera_height_m,
        "pitch_rad": c.pitch_rad,
    }))
    return p


@pytest.fixture
def env(db, settings, tmp_path):
    s = settings.model_copy(deep=True)
    s.geo.device_config = str(_device_yaml(tmp_path))
    s.ingest.sample_fps = 5.0
    storage = make_storage(s)
    return s, db, storage, tmp_path


def run_all(worker):
    n = 0
    while worker.run_once():
        n += 1
    return n


def test_two_drives_dedupe_then_repair(env):
    s, factory, storage, tmp = env
    base = SyntheticDrive()
    truth = [(*base.point_ahead(40, -0.8), 0.4), (*base.point_ahead(70, 1.0), 0.5)]
    d1 = SyntheticDrive(potholes=truth, seed=1, gps_noise_m=0.0)
    d2 = SyntheticDrive(potholes=truth, seed=2, gps_noise_m=1.5)
    d3 = SyntheticDrive(potholes=[], seed=3)        # both potholes fixed
    d4 = SyntheticDrive(potholes=[], seed=4)

    w = Worker(s, factory, storage, name="test-worker")
    ids = []
    for i, d in enumerate([d1, d2]):
        v, g = d.write(tmp / f"d{i}", f"drive{i}")
        ids.append(create_drive(factory, storage, v, g, "synthetic"))
    assert run_all(w) == 2

    with factory() as ses:
        drives = ses.query(Drive).all()
        assert all(d.status == "done" for d in drives), [d.stats for d in drives]
        assert all(d.raw_deleted and not storage.exists(f"raw/{d.id}/video.mp4") for d in drives)
        potholes = ses.query(Pothole).all()
        assert len(potholes) == 2, [(p.id, p.n_observations) for p in potholes]
        for p in potholes:
            g = to_shape(p.geom)
            err = min(haversine_m(g.y, g.x, t[0], t[1]) for t in truth)
            assert err < 1.5, err
            assert p.n_drives == 2 and p.status == "open"
            assert storage.exists(p.best_crop_key) and storage.exists(p.best_context_key)
        assert ses.query(Observation).count() >= 4
        assert drives[0].length_m == pytest.approx(8.0 * 12, rel=0.25)

    for i, d in enumerate([d3, d4]):
        v, g = d.write(tmp / f"r{i}", f"repair{i}")
        create_drive(factory, storage, v, g, "synthetic")
    run_all(w)
    with factory() as ses:
        statuses = {p.status for p in ses.query(Pothole).all()}
        assert statuses == {"likely_repaired"}
        kinds = [e.kind for e in ses.query(PotholeEvent).order_by(PotholeEvent.id)]
        assert kinds.count("missed") == 4 and kinds.count("likely_repaired") == 2

    # a pothole seen again reopens
    v, g = d1.write(tmp / "again", "again")
    create_drive(factory, storage, v, g, "synthetic")
    run_all(w)
    with factory() as ses:
        assert {p.status for p in ses.query(Pothole).all()} == {"open"}
        assert ses.query(Pothole).count() == 2


def test_ward_report_job(env):
    s, factory, storage, tmp = env
    base = SyntheticDrive()
    d = SyntheticDrive(potholes=[(*base.point_ahead(40, 0.0), 0.5)])
    v, g = d.write(tmp / "d", "d")
    create_drive(factory, storage, v, g, "synthetic")
    w = Worker(s, factory, storage)
    run_all(w)
    with factory() as ses:
        queue.enqueue(ses, "ward_report", {"ward": "Unassigned"})
        ses.commit()
    run_all(w)
    with factory() as ses:
        r = ses.query(Report).one()
        assert r.n_potholes == 1
        pdf = storage.get_bytes(r.pdf_key)
        assert pdf.startswith(b"%PDF") and len(pdf) > 3000
        csv = storage.get_bytes(r.csv_key).decode()
        assert "google.com/maps?q=" in csv and "pothole-map #" in csv


def test_bad_input_goes_to_dead_letter(env):
    s, factory, storage, tmp = env
    s.queue.max_attempts = 1
    bad = tmp / "bad.srt"
    bad.write_text("not an srt")
    vid = tmp / "bad.mp4"
    vid.write_bytes(b"\x00" * 100)
    with factory() as ses:
        d = Drive(status="uploaded", gps_format="srt", video_key="raw/x/video.mp4", gps_key="raw/x/gps.srt", stats={})
        ses.add(d)
        ses.flush()
        storage.put_file(d.video_key, vid)
        storage.put_file(d.gps_key, bad)
        queue.enqueue(ses, "process_drive", {"drive_id": d.id}, max_attempts=1)
        ses.commit()
        did = d.id
    Worker(s, factory, storage).run_once()
    with factory() as ses:
        assert ses.query(queue.Job).one().status == "dead"
        assert ses.get(Drive, did).status == "failed"
