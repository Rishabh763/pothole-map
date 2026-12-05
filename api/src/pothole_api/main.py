"""pothole-map HTTP API (FastAPI).

Reads are public (the map is meant to be shared with ward offices and civic groups); writes
(uploads, status changes, report generation) need the ``X-API-Key`` header.
Only blurred crops and generated reports are ever served; raw uploads are not exposed.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from geoalchemy2.shape import to_shape
from pothole import __version__, queue
from pothole.config import Settings, get_settings
from pothole.db.models import Coverage, Drive, Observation, Pothole, PotholeEvent, Report
from pothole.db.session import session_factory
from pothole.logging import configure_logging, get_logger
from pothole.storage import PUBLIC_PREFIXES, Storage, make_storage
from pydantic import BaseModel
from shapely.geometry import mapping
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

log = get_logger(__name__)
STATUSES = ("open", "likely_repaired", "repaired", "false_positive")


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.factory() as s:
        yield s


def require_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = request.app.state.settings.api.api_key
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(401, "missing or invalid X-API-Key")


DB = Annotated[Session, Depends(get_db)]


class StatusIn(BaseModel):
    status: str
    note: str | None = None


class ReportIn(BaseModel):
    ward: str


def create_app(
    settings: Settings | None = None, factory: sessionmaker[Session] | None = None, storage: Storage | None = None
) -> FastAPI:
    st = settings or get_settings()
    configure_logging(st.logging.level, st.logging.json_)
    app = FastAPI(title="pothole-map API", version=__version__)
    app.state.settings = st
    app.state.factory = factory or session_factory(st.database.url, st.database.echo)
    app.state.storage = storage or make_storage(st)
    app.add_middleware(
        CORSMiddleware, allow_origins=st.api.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )

    def media_url(key: str | None) -> str | None:
        return f"/api/media/{key}" if key else None

    def bbox_filter(col, bbox: str | None):  # type: ignore[no-untyped-def]
        if not bbox:
            return None
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox.split(","))
        except ValueError as e:
            raise HTTPException(422, "bbox must be minLon,minLat,maxLon,maxLat") from e
        return func.ST_Intersects(col, func.ST_MakeEnvelope(x1, y1, x2, y2, 4326))

    def pothole_feature(p: Pothole) -> dict[str, Any]:
        g = to_shape(p.geom)
        return {
            "type": "Feature",
            "id": p.id,
            "geometry": mapping(g),
            "properties": {
                "id": p.id, "cls": p.cls, "severity": p.severity, "severity_score": p.severity_score,
                "status": p.status, "max_conf": round(p.max_conf, 3), "width_m": p.width_m, "area_m2": p.area_m2,
                "n_observations": p.n_observations, "n_drives": p.n_drives, "road_name": p.road_name,
                "ward": p.ward, "first_seen": _iso(p.first_seen), "last_seen": _iso(p.last_seen),
                "photo_url": media_url(p.best_crop_key), "context_url": media_url(p.best_context_key),
            },
        }

    @app.get("/api/health")
    def health(s: DB) -> dict[str, Any]:
        s.execute(text("SELECT 1"))
        return {"status": "ok", "version": __version__}

    @app.get("/api/stats")
    def stats(s: DB) -> dict[str, Any]:
        by_status = dict(s.execute(select(Pothole.status, func.count()).group_by(Pothole.status)).all())
        by_sev = dict(
            s.execute(select(Pothole.severity, func.count()).where(Pothole.status == "open").group_by(Pothole.severity)).all()
        )
        km = (s.scalar(select(func.coalesce(func.sum(Coverage.length_m), 0.0))) or 0.0) / 1000.0
        drives = s.scalar(select(func.count()).select_from(Drive).where(Drive.status == "done")) or 0
        return {
            "potholes_total": sum(by_status.values()), "by_status": by_status, "open_by_severity": by_sev,
            "km_surveyed": round(km, 2), "drives": drives,
        }

    @app.get("/api/potholes")
    def potholes(
        s: DB,
        bbox: str | None = None,
        status: Annotated[list[str] | None, Query()] = None,
        severity: Annotated[list[str] | None, Query()] = None,
        ward: str | None = None,
        limit: int = Query(5000, le=20000),
    ) -> dict[str, Any]:
        q = select(Pothole)
        if (f := bbox_filter(Pothole.geom, bbox)) is not None:
            q = q.where(f)
        q = q.where(Pothole.status.in_(status or ["open", "likely_repaired"]))
        if severity:
            q = q.where(Pothole.severity.in_(severity))
        if ward:
            q = q.where(Pothole.ward.is_(None) if ward == "Unassigned" else Pothole.ward == ward)
        rows = s.scalars(q.order_by(Pothole.severity_score.desc()).limit(limit)).all()
        return {"type": "FeatureCollection", "features": [pothole_feature(p) for p in rows]}

    @app.get("/api/potholes/{pid}")
    def pothole_detail(pid: int, s: DB) -> dict[str, Any]:
        p = s.get(Pothole, pid)
        if p is None:
            raise HTTPException(404, "not found")
        obs = s.scalars(select(Observation).where(Observation.pothole_id == pid).order_by(Observation.t_start)).all()
        events = s.scalars(select(PotholeEvent).where(PotholeEvent.pothole_id == pid).order_by(PotholeEvent.at)).all()
        feat = pothole_feature(p)
        feat["properties"]["observations"] = [
            {
                "id": o.id, "drive_id": o.drive_id, "cls": o.cls, "max_conf": o.max_conf, "t_start": _iso(o.t_start),
                "distance_m": o.distance_m, "match_score": o.match_score, "photo_url": media_url(o.crop_key),
            }
            for o in obs
        ]
        feat["properties"]["events"] = [
            {"kind": e.kind, "drive_id": e.drive_id, "at": _iso(e.at), "detail": e.detail} for e in events
        ]
        return feat

    @app.patch("/api/potholes/{pid}", dependencies=[Depends(require_key)])
    def set_status(pid: int, body: StatusIn, s: DB) -> dict[str, Any]:
        if body.status not in STATUSES:
            raise HTTPException(422, f"status must be one of {STATUSES}")
        p = s.get(Pothole, pid)
        if p is None:
            raise HTTPException(404, "not found")
        p.status = body.status
        if body.status == "open":
            p.miss_count = 0
        s.add(PotholeEvent(pothole_id=pid, kind="status_set", detail={"status": body.status, "note": body.note}))
        s.commit()
        return pothole_feature(p)

    @app.get("/api/coverage")
    def coverage(s: DB, bbox: str | None = None, tolerance: float = 0.00002) -> dict[str, Any]:
        q = select(Coverage.id, Coverage.drive_id, Coverage.length_m, func.ST_Simplify(Coverage.geom, tolerance))
        if (f := bbox_filter(Coverage.geom, bbox)) is not None:
            q = q.where(f)
        feats = [
            {"type": "Feature", "id": cid, "geometry": mapping(to_shape(g)),
             "properties": {"drive_id": did, "length_m": length}}
            for cid, did, length, g in s.execute(q).all()
        ]
        return {"type": "FeatureCollection", "features": feats}

    @app.get("/api/wards")
    def wards(s: DB) -> list[dict[str, Any]]:
        ward_col = func.coalesce(Pothole.ward, "Unassigned")
        rows = s.execute(
            select(ward_col, Pothole.severity, func.count())
            .where(Pothole.status == "open").group_by(ward_col, Pothole.severity)
        ).all()
        out: dict[str, dict[str, Any]] = {}
        for w, sev, n in rows:
            d = out.setdefault(w, {"ward": w, "open": 0, "high": 0, "medium": 0, "low": 0})
            d["open"] += n
            d[sev] = d.get(sev, 0) + n
        return sorted(out.values(), key=lambda d: (-d["high"], -d["open"], d["ward"]))

    @app.post("/api/drives", status_code=202, dependencies=[Depends(require_key)])
    def upload_drive(
        s: DB,
        video: Annotated[UploadFile, File()],
        gps: Annotated[UploadFile, File()],
        device_id: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        fmt = Path(gps.filename or "").suffix.lower().lstrip(".")
        if fmt not in ("srt", "gpx"):
            raise HTTPException(422, "gps must be a .srt or .gpx file")
        vext = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
        if vext not in (".mp4", ".mov", ".mkv", ".3gp", ".webm"):
            raise HTTPException(422, "unsupported video container")
        storage: Storage = app.state.storage
        d = Drive(device_id=device_id, status="uploaded", gps_format=fmt, stats={})
        s.add(d)
        s.flush()
        d.video_key, d.gps_key = f"raw/{d.id}/video{vext}", f"raw/{d.id}/gps.{fmt}"
        storage.put_stream(d.video_key, video.file, video.content_type or "video/mp4")
        storage.put_stream(d.gps_key, gps.file, "text/plain")
        job = queue.enqueue(s, "process_drive", {"drive_id": d.id}, max_attempts=st.queue.max_attempts)
        s.commit()
        return {"drive_id": d.id, "job_id": job.id, "status": d.status}

    @app.get("/api/drives")
    def drives(s: DB, limit: int = 100) -> list[dict[str, Any]]:
        rows = s.scalars(select(Drive).order_by(Drive.id.desc()).limit(limit)).all()
        return [_drive(d) for d in rows]

    @app.get("/api/drives/{did}")
    def drive(did: int, s: DB) -> dict[str, Any]:
        d = s.get(Drive, did)
        if d is None:
            raise HTTPException(404, "not found")
        jobs = s.scalars(
            select(queue.Job).where(queue.Job.kind == "process_drive", queue.Job.payload["drive_id"].as_integer() == did)
        ).all()
        return {**_drive(d), "jobs": [{"id": j.id, "status": j.status, "attempts": j.attempts,
                                        "last_error": (j.last_error or "")[-500:] or None} for j in jobs]}

    @app.post("/api/reports", status_code=202, dependencies=[Depends(require_key)])
    def request_report(body: ReportIn, s: DB) -> dict[str, Any]:
        job = queue.enqueue(s, "ward_report", {"ward": body.ward})
        s.commit()
        return {"job_id": job.id}

    @app.get("/api/reports")
    def reports(s: DB, ward: str | None = None) -> list[dict[str, Any]]:
        q = select(Report).order_by(Report.id.desc()).limit(200)
        if ward:
            q = q.where(Report.ward == ward)
        return [
            {"id": r.id, "ward": r.ward, "status": r.status, "n_potholes": r.n_potholes,
             "created_at": _iso(r.created_at), "pdf_url": f"/api/reports/{r.id}/pdf", "csv_url": f"/api/reports/{r.id}/csv"}
            for r in s.scalars(q).all()
        ]

    @app.get("/api/reports/{rid}/{fmt}")
    def report_file(rid: int, fmt: str, s: DB) -> Response:
        r = s.get(Report, rid)
        if r is None or fmt not in ("pdf", "csv"):
            raise HTTPException(404, "not found")
        key = r.pdf_key if fmt == "pdf" else r.csv_key
        if not key:
            raise HTTPException(404, "report not ready")
        data = app.state.storage.get_bytes(key)
        media = "application/pdf" if fmt == "pdf" else "text/csv"
        name = f"pothole-report-{r.ward}-{r.id}.{fmt}".replace(" ", "_")
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/api/media/{key:path}")
    def media(key: str) -> Response:
        if not key.startswith(PUBLIC_PREFIXES) or ".." in key:
            raise HTTPException(404, "not found")
        try:
            data = app.state.storage.get_bytes(key)
        except Exception as e:
            raise HTTPException(404, "not found") from e
        return Response(data, media_type="image/jpeg" if key.endswith(".jpg") else "application/octet-stream",
                        headers={"Cache-Control": "public, max-age=86400"})

    return app


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _drive(d: Drive) -> dict[str, Any]:
    return {
        "id": d.id, "device_id": d.device_id, "status": d.status, "started_at": _iso(d.started_at),
        "length_m": d.length_m, "stats": d.stats, "raw_deleted": d.raw_deleted, "created_at": _iso(d.created_at),
    }


def app_factory() -> FastAPI:  # for `uvicorn --factory pothole_api.main:app_factory`
    return create_app()
