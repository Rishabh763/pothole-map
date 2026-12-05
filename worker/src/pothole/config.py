"""Configuration: YAML files layered with environment variables.

Order (later wins): configs/default.yaml -> $POTHOLE_CONFIG (optional YAML) -> env vars
named POTHOLE__SECTION__KEY (nested keys joined with a double underscore). Env values are
parsed as YAML scalars, so ``POTHOLE__INGEST__SAMPLE_FPS=3`` becomes the float 3.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(os.environ.get("POTHOLE_ROOT", Path(__file__).resolve().parents[3]))
DEFAULT_CONFIG = Path(os.environ.get("POTHOLE_DEFAULT_CONFIG", REPO_ROOT / "configs" / "default.yaml"))
ENV_PREFIX = "POTHOLE__"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatabaseCfg(_Section):
    url: str
    echo: bool = False


class StorageCfg(_Section):
    backend: str = "s3"
    endpoint_url: str | None = None
    region: str = "auto"
    bucket: str = "pothole-map"
    access_key_id: str | None = None
    secret_access_key: str | None = None
    local_root: str = "./data/storage"


class LoggingCfg(_Section):
    level: str = "INFO"
    json_: bool = Field(True, alias="json")


class IngestCfg(_Section):
    sample_fps: float = 5.0
    min_speed_kmh: float = 2.0
    max_gps_gap_s: float = 3.0
    max_hdop: float = 5.0
    heading_window_s: float = 3.0
    min_heading_move_m: float = 1.0
    timezone: str = "Asia/Kolkata"
    video_start_override: str | None = None
    video_start_offset_s: float = 0.0
    delete_raw_after_processing: bool = True


class PrivacyCfg(_Section):
    face_detector: str = "yunet"
    plate_detector: str = "onnx"
    yunet_model: str = "models/face_detection_yunet_2023mar.onnx"
    plate_model: str = "models/license_plate_detector.onnx"
    plate_input_size: int = 640
    face_score_threshold: float = 0.6
    plate_score_threshold: float = 0.3
    blur_kernel_frac: float = 0.5
    box_padding_frac: float = 0.15
    fail_closed: bool = True


class MockDetectCfg(_Section):
    mode: str = "blob"
    cls: str = "D40"
    fixed_boxes: list[list[float]] = []


class DetectCfg(_Section):
    backend: str = "onnx"
    weights: str | None = None
    config_file: str | None = None
    imgsz: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.5
    class_names: list[str] = ["D00", "D10", "D20", "D40"]
    keep_classes: list[str] = ["D00", "D10", "D20", "D40"]
    mock: MockDetectCfg = MockDetectCfg()


class TrackCfg(_Section):
    lost_track_buffer: int = 15
    track_activation_threshold: float = 0.3
    minimum_consecutive_frames: int = 2
    minimum_iou_threshold: float = -0.3
    iou: Literal["iou", "giou", "diou", "ciou"] = "diou"
    high_conf_det_threshold: float = 0.5
    min_track_frames: int = 2
    crop_padding_frac: float = 0.35
    context_max_width: int = 960


class SnapCfg(_Section):
    enabled: bool = True
    graph_path: str = "data/osm/mumbai_drive.graphml"
    place: str = "Mumbai, Maharashtra, India"
    network_type: str = "drive"
    max_distance_m: float = 25.0
    max_bearing_diff_deg: float = 45.0
    two_way_either_direction: bool = True


class GeoCfg(_Section):
    device_config: str = "configs/device.yaml"
    min_alpha_rad: float = 0.01
    max_distance_m: float = 30.0
    snap: SnapCfg = SnapCfg()


class FusionCfg(_Section):
    search_radius_m: float = 12.0
    gps_sigma_m: float = 4.0
    range_sigma_frac: float = 0.08
    w_geo: float = 0.6
    w_visual: float = 0.25
    w_class: float = 0.15
    match_threshold: float = 0.45
    max_heading_diff_deg: float = 60.0
    allow_opposite_direction_same_road: bool = True


class SeverityCfg(_Section):
    class_weight: dict[str, float] = {"D40": 1.0, "D20": 0.6, "D10": 0.35, "D00": 0.3}
    area_ref_m2: float = 0.5
    thresholds: dict[str, float] = {"medium": 0.4, "high": 0.7}


class RepairCfg(_Section):
    min_view_distance_m: float = 3.0
    max_view_distance_m: float = 15.0
    half_fov_deg: float = 30.0
    misses_to_repaired: int = 2


class ComplaintChannel(_Section):
    name: str
    detail: str = ""


class ReportsCfg(_Section):
    title: str = "Road damage report"
    organisation: str = "pothole-map volunteers"
    max_potholes_per_report: int = 200
    complaint_channels: list[ComplaintChannel] = []
    wards_geojson: str | None = None
    ward_name_field: str = "name"


class ApiCfg(_Section):
    api_key: str = "change-me"
    max_upload_mb: int = 2048
    cors_origins: list[str] = []


class QueueCfg(_Section):
    lease_seconds: int = 900
    poll_interval_s: float = 2.0
    max_attempts: int = 4
    backoff_base_s: float = 30.0
    backoff_max_s: float = 3600.0


class Settings(_Section):
    database: DatabaseCfg
    storage: StorageCfg = StorageCfg()
    logging: LoggingCfg = LoggingCfg()
    ingest: IngestCfg = IngestCfg()
    privacy: PrivacyCfg = PrivacyCfg()
    detect: DetectCfg = DetectCfg()
    track: TrackCfg = TrackCfg()
    geo: GeoCfg = GeoCfg()
    fusion: FusionCfg = FusionCfg()
    severity: SeverityCfg = SeverityCfg()
    repair: RepairCfg = RepairCfg()
    reports: ReportsCfg = ReportsCfg()
    api: ApiCfg = ApiCfg()
    queue: QueueCfg = QueueCfg()

    def resolve_path(self, p: str | None) -> Path | None:
        """Resolve a config-relative path against the repo root (absolute paths kept)."""
        if p is None:
            return None
        path = Path(p)
        return path if path.is_absolute() else REPO_ROOT / path


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    environ = dict(os.environ if environ is None else environ)
    result: dict[str, Any] = {}
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in key[len(ENV_PREFIX):].split("__") if p]
        if not parts:
            continue
        node = result
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw) if raw != "" else None
    return result


def load_settings(
    path: str | Path | None = None, environ: dict[str, str] | None = None
) -> Settings:
    data: dict[str, Any] = yaml.safe_load(DEFAULT_CONFIG.read_text()) or {}
    extra = path or (environ or os.environ).get("POTHOLE_CONFIG")
    if extra:
        data = deep_merge(data, yaml.safe_load(Path(extra).read_text()) or {})
    data = deep_merge(data, env_overrides(environ))
    return Settings.model_validate(data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
