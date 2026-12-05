from __future__ import annotations

from pothole.config import Settings
from pothole.detect.base import Detector


def build_detector(settings: Settings) -> Detector:
    cfg = settings.detect
    backend = cfg.backend
    if backend == "mock":
        from pothole.detect.mock import MockDetector

        return MockDetector(cfg.mock.mode, cfg.mock.cls, cfg.mock.fixed_boxes)
    weights = settings.resolve_path(cfg.weights)
    if weights is None:
        raise ValueError(f"detect.weights is required for backend {backend!r}")
    if backend == "onnx":
        from pothole.detect.yolo import OnnxYoloDetector

        return OnnxYoloDetector(
            weights, cfg.class_names, cfg.keep_classes, cfg.imgsz, cfg.conf_threshold, cfg.iou_threshold
        )
    if backend == "ultralytics":
        from pothole.detect.yolo import UltralyticsDetector

        return UltralyticsDetector(
            weights, cfg.class_names, cfg.keep_classes, cfg.imgsz, cfg.conf_threshold, cfg.iou_threshold
        )
    if backend == "detectron2":
        from pothole.detect.detectron2_backend import Detectron2Detector

        if not cfg.config_file:
            raise ValueError("detect.config_file is required for detectron2")
        return Detectron2Detector(cfg.config_file, weights, cfg.class_names, cfg.keep_classes, cfg.conf_threshold)
    raise ValueError(f"unknown detect backend {backend!r}")
