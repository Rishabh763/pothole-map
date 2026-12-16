"""YOLO backends.

* ``OnnxYoloDetector``: CPU-friendly path using onnxruntime only (no torch). Accepts models
  exported with ``YOLO("best.pt").export(format="onnx")`` (raw output ``(1, 4+nc, N)``,
  NMS done here), ``export(format="onnx", nms=True)`` (output ``(1, N, 6)`` =
  x1, y1, x2, y2, score, class), or a YOLOv9 "end2end" export such as the
  open-image-models licence-plate detectors (output ``(N, 7)`` = batch, x1, y1, x2, y2,
  class, score).
* ``UltralyticsDetector``: runs ``.pt`` (or any Ultralytics-loadable format) through
  ``ultralytics.YOLO.predict``. Optional extra: ``pip install pothole-worker[yolo]``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pothole.detect.base import Detection, filter_classes


def letterbox(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio and pad to ``size`` (h, w) like Ultralytics (pad value 114)."""
    h, w = img.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    padw, padh = (tw - nw) / 2, (th - nh) / 2
    top, bottom = round(padh - 0.1), round(padh + 0.1)
    left, right = round(padw - 0.1), round(padw + 0.1)
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Plain greedy NMS on xyxy boxes; returns kept indices (descending score)."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def decode_output(
    out: np.ndarray, conf: float, iou: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a YOLO ONNX output into (xyxy, scores, class_ids) in letterboxed pixels."""
    out = np.asarray(out)
    if out.ndim == 2 and out.shape[1] == 7:
        # YOLOv9 end2end export (open-image-models): rows of batch, x1, y1, x2, y2, class, score
        out = out[out[:, 0] == 0] if len(out) else out
        m = out[:, 6] >= conf
        return out[m, 1:5].astype(np.float32), out[m, 6].astype(np.float32), out[m, 5].astype(np.int64)
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {out.shape}")
    if out.shape[1] == 6:
        # post-NMS export (nms=True): rows of x1, y1, x2, y2, score, class
        m = out[:, 4] >= conf
        return out[m, :4].astype(np.float32), out[m, 4].astype(np.float32), out[m, 5].astype(np.int64)
    preds = out.T  # Ultralytics raw layout is (4 + nc, N) -> (N, 4 + nc)
    cls_scores = preds[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(preds)), cls_ids]
    m = scores >= conf
    preds, scores, cls_ids = preds[m], scores[m], cls_ids[m]
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    # class-aware NMS via coordinate offsets
    offset = cls_ids[:, None].astype(np.float32) * 10000.0
    keep = nms(boxes + offset, scores, iou)
    return boxes[keep].astype(np.float32), scores[keep].astype(np.float32), cls_ids[keep].astype(np.int64)


class OnnxYoloRunner:
    def __init__(self, model_path: str | Path, imgsz: int = 640, conf: float = 0.25, iou: float = 0.5):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        fixed = all(isinstance(d, int) for d in shape[2:4])
        self.size = (int(shape[2]), int(shape[3])) if fixed else (imgsz, imgsz)
        self.conf, self.iou = conf, iou

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        img, r, (padx, pady) = letterbox(frame, self.size)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: blob})[0]
        boxes, scores, cls_ids = decode_output(out, self.conf, self.iou)
        if len(boxes):
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - padx) / r
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pady) / r
            h, w = frame.shape[:2]
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return boxes, scores, cls_ids


class OnnxYoloDetector:
    name = "yolo-onnx"

    def __init__(
        self, weights: str | Path, class_names: list[str], keep_classes: list[str],
        imgsz: int = 640, conf: float = 0.25, iou: float = 0.5,
    ) -> None:
        if not Path(weights).exists():
            raise FileNotFoundError(f"ONNX weights not found: {weights}")
        self.runner = OnnxYoloRunner(weights, imgsz, conf, iou)
        self.class_names, self.keep = class_names, keep_classes

    def detect(self, frame: np.ndarray) -> list[Detection]:
        boxes, scores, cls_ids = self.runner(frame)
        return filter_classes(boxes, scores, cls_ids, self.class_names, self.keep)


class UltralyticsDetector:
    name = "yolo-ultralytics"

    def __init__(
        self, weights: str | Path, class_names: list[str] | None, keep_classes: list[str],
        imgsz: int = 640, conf: float = 0.25, iou: float = 0.5, device: str = "cpu",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("install the 'yolo' extra: pip install 'pothole-worker[yolo]'") from e
        self.model = YOLO(str(weights))
        names = self.model.names
        self.class_names = class_names or [names[i] for i in sorted(names)]
        self.keep, self.imgsz, self.conf, self.iou, self.device = keep_classes, imgsz, conf, iou, device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device, verbose=False
        )[0]
        b = res.boxes
        return filter_classes(
            b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), self.class_names, self.keep
        )
