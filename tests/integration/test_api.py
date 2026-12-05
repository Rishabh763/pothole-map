
import pytest
from fastapi.testclient import TestClient
from pothole.storage import make_storage
from pothole.synthetic import SyntheticDrive
from pothole.worker import Worker
from pothole_api.main import create_app

from tests.conftest import requires_ffmpeg
from tests.integration.test_pipeline_e2e import _device_yaml


@pytest.fixture
def client(db, settings, tmp_path):
    s = settings.model_copy(deep=True)
    s.geo.device_config = str(_device_yaml(tmp_path))
    s.api.api_key = "test-key"
    storage = make_storage(s)
    app = create_app(s, db, storage)
    return TestClient(app), s, db, storage


def test_health_and_empty(client):
    c, *_ = client
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/potholes").json() == {"type": "FeatureCollection", "features": []}
    assert c.get("/api/stats").json()["potholes_total"] == 0


def test_writes_need_key(client):
    c, *_ = client
    assert c.post("/api/reports", json={"ward": "S"}).status_code == 401
    assert c.post("/api/reports", json={"ward": "S"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/api/reports", json={"ward": "S"}, headers={"X-API-Key": "test-key"}).status_code == 202


def test_media_only_serves_public_prefixes(client):
    c, _, _, storage = client
    storage.put_bytes("raw/1/video.mp4", b"secret")
    storage.put_bytes("crops/1/a.jpg", b"jpg")
    assert c.get("/api/media/raw/1/video.mp4").status_code == 404
    assert c.get("/api/media/crops/1/a.jpg").content == b"jpg"
    assert c.get("/api/media/crops/../raw/1/video.mp4").status_code == 404


@requires_ffmpeg
def test_upload_process_and_query(client, tmp_path):
    c, s, db, storage = client
    base = SyntheticDrive()
    d = SyntheticDrive(potholes=[(*base.point_ahead(40, 0.5), 0.5)])
    v, g = d.write(tmp_path / "d", "d")
    r = c.post(
        "/api/drives", headers={"X-API-Key": "test-key"},
        files={"video": ("d.mp4", v.read_bytes(), "video/mp4"), "gps": ("d.srt", g.read_bytes(), "text/plain")},
        data={"device_id": "synthetic"},
    )
    assert r.status_code == 202, r.text
    did = r.json()["drive_id"]
    assert c.post("/api/drives", headers={"X-API-Key": "test-key"},
                  files={"video": ("d.mp4", b"x"), "gps": ("d.txt", b"x")}).status_code == 422
    Worker(s, db, storage).run_once()
    assert c.get(f"/api/drives/{did}").json()["status"] == "done"
    fc = c.get("/api/potholes").json()
    assert len(fc["features"]) == 1
    f = fc["features"][0]
    assert f["properties"]["cls"] == "D40" and f["properties"]["photo_url"].startswith("/api/media/crops/")
    assert c.get(f["properties"]["photo_url"]).headers["content-type"] == "image/jpeg"
    lon, lat = f["geometry"]["coordinates"]
    assert c.get(f"/api/potholes?bbox={lon-0.001},{lat-0.001},{lon+0.001},{lat+0.001}").json()["features"]
    assert not c.get("/api/potholes?bbox=0,0,1,1").json()["features"]
    detail = c.get(f"/api/potholes/{f['id']}").json()
    assert detail["properties"]["events"][0]["kind"] == "created"
    assert c.get("/api/coverage").json()["features"]
    assert c.get("/api/wards").json()[0]["ward"] == "Unassigned"
    st = c.get("/api/stats").json()
    assert st["km_surveyed"] > 0.05 and st["drives"] == 1
    r = c.patch(f"/api/potholes/{f['id']}", json={"status": "repaired"}, headers={"X-API-Key": "test-key"})
    assert r.json()["properties"]["status"] == "repaired"
    assert c.get("/api/potholes").json()["features"] == []
    # report
    c.post("/api/reports", json={"ward": "Unassigned"}, headers={"X-API-Key": "test-key"})
    c.patch(f"/api/potholes/{f['id']}", json={"status": "open"}, headers={"X-API-Key": "test-key"})
    Worker(s, db, storage).run_once()
    rep = c.get("/api/reports").json()[0]
    pdf = c.get(rep["pdf_url"])
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
