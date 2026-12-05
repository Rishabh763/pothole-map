"""End-to-end processing of one drive (video + GPS) into observations and potholes."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from geoalchemy2.shape import from_shape
from shapely.geometry import Point
from sqlalchemy import delete
from sqlalchemy.orm import Session, sessionmaker

from pothole.config import Settings
from pothole.db.models import Drive, Observation
from pothole.detect.base import Detector
from pothole.fusion.cluster import fuse_drive, observation_sigma
from pothole.fusion.repair import update_repairs
from pothole.fusion.visual import hsv_hist, phash_hex
from pothole.geo.projection import CameraModel, project_box
from pothole.geo.snap import RoadSnapper
from pothole.ingest.coverage import build_coverage, store_coverage
from pothole.ingest.gpx_parser import parse_gpx
from pothole.ingest.srt_parser import derive_video_start, entries_to_fixes, parse_srt
from pothole.ingest.sync import SyncParams, sync_frames
from pothole.ingest.types import GpsFix
from pothole.ingest.video import iter_frames, probe, sample_indices
from pothole.logging import get_logger
from pothole.privacy.blur import Anonymizer
from pothole.reports.wards import assign_wards
from pothole.storage import Storage
from pothole.track.aggregate import TrackAggregator, context_image, crop_with_padding, encode_jpeg
from pothole.track.tracker import DamageTracker

log = get_logger(__name__)


@dataclass
class Components:
    detector: Detector
    anonymizer: Anonymizer
    snapper: RoadSnapper | None = None


def load_gps(path: Path, fmt: str, settings: Settings, creation_time: datetime | None) -> tuple[list[GpsFix], datetime]:
    cfg = settings.ingest
    override = datetime.fromisoformat(cfg.video_start_override) if cfg.video_start_override else None
    if fmt == "srt":
        entries = parse_srt(path)
        start = override or derive_video_start(entries, cfg.timezone) or creation_time
        if start is None:
            raise ValueError("cannot determine video start time (no timestamps in SRT and no creation_time)")
        start = start.astimezone(UTC) + timedelta(seconds=cfg.video_start_offset_s)
        return entries_to_fixes(entries, start), start
    if fmt == "gpx":
        fixes = parse_gpx(path, cfg.max_hdop)
        start = override or creation_time
        if start is None:
            raise ValueError("GPX needs the video creation_time or ingest.video_start_override")
        return fixes, start.astimezone(UTC) + timedelta(seconds=cfg.video_start_offset_s)
    raise ValueError(f"unknown GPS format {fmt!r}")


def camera_for(settings: Settings, device_id: str | None) -> CameraModel:
    base = settings.resolve_path(settings.geo.device_config)
    assert base is not None
    if device_id:
        per_device = base.parent / "devices" / f"{device_id}.yaml"
        if per_device.exists():
            return CameraModel.from_yaml(per_device)
    if not base.exists():
        raise FileNotFoundError(f"{base} missing: copy configs/device.example.yaml and calibrate (see README)")
    return CameraModel.from_yaml(base)


def process_drive(
    settings: Settings, factory: sessionmaker[Session], storage: Storage, drive_id: int, comp: Components
) -> dict[str, Any]:
    with factory() as s:
        drive = s.get(Drive, drive_id)
        if drive is None:
            raise ValueError(f"drive {drive_id} not found")
        drive.status = "processing"
        s.commit()
        video_key, gps_key, gps_fmt, device_id = drive.video_key, drive.gps_key, drive.gps_format, drive.device_id
    if not video_key or not gps_key or not gps_fmt:
        raise ValueError("drive has no video/GPS uploaded (raw data may already be deleted)")

    with tempfile.TemporaryDirectory(prefix="pothole-") as td:
        vpath = storage.download(video_key, Path(td) / Path(video_key).name)
        gpath = storage.download(gps_key, Path(td) / Path(gps_key).name)
        info = probe(vpath)
        fixes, start = load_gps(gpath, gps_fmt, settings, info.creation_time)
        ic = settings.ingest
        params = SyncParams(ic.sample_fps, ic.min_speed_kmh, ic.max_gps_gap_s, ic.heading_window_s, ic.min_heading_move_m)
        indices = sample_indices(info.n_frames, info.fps, ic.sample_fps)
        poses, dropped = sync_frames(fixes, start, info.fps, indices, params)
        pose_by_idx = {p.frame_idx: p for p in poses}
        tracker = DamageTracker(settings.track, frame_rate=min(ic.sample_fps, info.fps))
        agg = TrackAggregator()
        cam: CameraModel | None = None
        n_frames = n_dets = 0
        for idx, frame in iter_frames(vpath, sorted(pose_by_idx)):
            pose = pose_by_idx[idx]
            if cam is None:
                cam = camera_for(settings, device_id).scaled_to(frame.shape[1], frame.shape[0])
            dets = comp.detector.detect(frame)
            n_frames += 1
            n_dets += len(dets)
            for tid, det in tracker.update(dets, timestamp=pose.video_t):
                agg.add(tid, det, pose, frame)
        summaries = agg.summarize(settings.track.min_track_frames)

    with factory() as s:
        # idempotent re-runs: remove this drive's earlier (unfused or partial) observations
        s.execute(delete(Observation).where(Observation.drive_id == drive_id))
        n_obs = 0
        for t in summaries:
            assert cam is not None
            near = t.nearest
            est = project_box(
                cam, near.det.bbox_xyxy, near.pose.lat, near.pose.lon, near.pose.heading_deg,
                settings.geo.min_alpha_rad, settings.geo.max_distance_m,
            )
            if est is None:
                continue
            snap = comp.snapper.snap(est.lat, est.lon, near.pose.heading_deg) if comp.snapper else None
            blurred, _ = comp.anonymizer(t.best_frame)
            crop = crop_with_padding(blurred, t.best.det.bbox_xyxy, settings.track.crop_padding_frac)
            ctx = context_image(blurred, t.best.det.bbox_xyxy, settings.track.context_max_width)
            crop_key = f"crops/{drive_id}/track{t.track_id}_crop.jpg"
            ctx_key = f"crops/{drive_id}/track{t.track_id}_context.jpg"
            storage.put_bytes(crop_key, encode_jpeg(crop), "image/jpeg")
            storage.put_bytes(ctx_key, encode_jpeg(ctx), "image/jpeg")
            s.add(
                Observation(
                    drive_id=drive_id, track_id=t.track_id, cls=t.cls, max_conf=t.max_conf, n_frames=t.n_frames,
                    t_start=t.t_start, t_end=t.t_end,
                    geom=from_shape(Point(est.lon, est.lat), srid=4326),
                    cam_geom=from_shape(Point(near.pose.lon, near.pose.lat), srid=4326),
                    heading_deg=near.pose.heading_deg, distance_m=est.distance_m,
                    sigma_m=observation_sigma(est.distance_m, settings.fusion),
                    width_m=est.width_m, area_m2=est.area_m2, bbox=list(near.det.bbox_xyxy),
                    phash=phash_hex(crop), hist=hsv_hist(crop), crop_key=crop_key, context_key=ctx_key,
                    edge_id=snap.edge_id if snap else None, road_name=snap.road_name if snap else None,
                )
            )
            n_obs += 1
        s.flush()
        tracks = build_coverage(poses)
        length = store_coverage(s, drive_id, tracks)
        s.flush()
        fusion = fuse_drive(s, drive_id, settings.fusion, settings.severity)
        repairs = update_repairs(s, drive_id, settings.repair)
        assign_wards(s)
        drive = s.get(Drive, drive_id)
        assert drive is not None
        stats = {
            "frames_sampled": len(indices), "frames_used": n_frames, "frames_dropped": dropped,
            "detections": n_dets, "tracks": len(summaries), "observations": n_obs,
            "fusion": fusion, "repairs": repairs, "fps": info.fps, "duration_s": info.duration_s,
        }
        drive.status, drive.length_m, drive.stats = "done", length, stats
        drive.started_at = start
        drive.ended_at = start + timedelta(seconds=info.duration_s)
        s.commit()

    if settings.ingest.delete_raw_after_processing:
        for key in (video_key, gps_key):
            storage.delete(key)
        with factory() as s:
            d = s.get(Drive, drive_id)
            if d is not None:
                d.raw_deleted, d.video_key = True, None
                s.commit()
    log.info("drive_processed", drive_id=drive_id, **{k: v for k, v in stats.items() if k != "frames_dropped"})
    return stats
