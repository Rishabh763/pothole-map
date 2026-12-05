"""Detectron2 Faster R-CNN backend (e.g. an existing RDD2020-India model).

detectron2 is an optional dependency that is not published on PyPI; install with
``pip install 'git+https://github.com/facebookresearch/detectron2.git'`` (needs torch).
The config may be a path to your training YAML or a model-zoo name such as
``COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml``; weights are your fine-tuned .pth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pothole.detect.base import Detection, filter_classes


class Detectron2Detector:
    name = "detectron2"

    def __init__(
        self, config_file: str, weights: str | Path, class_names: list[str], keep_classes: list[str],
        conf: float = 0.25, device: str = "cpu",
    ) -> None:
        try:
            from detectron2 import model_zoo
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "detectron2 is not installed; pip install 'git+https://github.com/facebookresearch/detectron2.git'"
            ) from e
        cfg = get_cfg()
        cfg_path = config_file if Path(config_file).exists() else model_zoo.get_config_file(config_file)
        cfg.merge_from_file(cfg_path)
        cfg.MODEL.WEIGHTS = str(weights)
        cfg.MODEL.DEVICE = device
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(class_names)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf
        cfg.INPUT.FORMAT = "BGR"
        self.predictor = DefaultPredictor(cfg)
        self.class_names, self.keep = class_names, keep_classes

    def detect(self, frame: np.ndarray) -> list[Detection]:
        inst = self.predictor(frame)["instances"].to("cpu")
        return filter_classes(
            inst.pred_boxes.tensor.numpy(), inst.scores.numpy(), inst.pred_classes.numpy(),
            self.class_names, self.keep,
        )
