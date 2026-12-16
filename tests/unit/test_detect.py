import numpy as np
import pytest
from pothole.detect.base import Detection, filter_classes
from pothole.detect.mock import MockDetector
from pothole.detect.yolo import decode_output, letterbox, nms


def test_letterbox_shape_and_offsets():
    img = np.zeros((360, 640, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3)
    assert r == 1.0 and px == 0 and py == 140


def test_nms_suppresses_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert keep.tolist() == [0, 2]


def test_decode_raw_yolo_output():
    # (1, 4 + nc, N) with nc=5 (4 damage classes + 1 hard negative), N=3 predictions
    out = np.zeros((1, 9, 3), np.float32)
    out[0, :4, 0] = [100, 100, 20, 20]; out[0, 4 + 3, 0] = 0.9   # D40
    out[0, :4, 1] = [101, 101, 20, 20]; out[0, 4 + 3, 1] = 0.6   # duplicate -> NMS
    out[0, :4, 2] = [300, 300, 40, 10]; out[0, 4 + 4, 2] = 0.8   # class 4 = manhole
    boxes, scores, cls = decode_output(out, conf=0.25, iou=0.5)
    assert len(boxes) == 2
    assert boxes[0].tolist() == pytest.approx([90, 90, 110, 110])
    dets = filter_classes(boxes, scores, cls, ["D00", "D10", "D20", "D40", "manhole"], ["D00", "D10", "D20", "D40"])
    assert [d.cls for d in dets] == ["D40"]


def test_decode_nms_export_output():
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [10, 20, 30, 40, 0.8, 0]
    out[0, 1] = [50, 60, 70, 80, 0.1, 2]
    boxes, _scores, cls = decode_output(out, conf=0.25, iou=0.5)
    assert boxes.tolist() == [[10, 20, 30, 40]] and cls.tolist() == [0]


def test_decode_end2end_output():
    # open-image-models YOLOv9 end2end: (N, 7) = batch, x1, y1, x2, y2, class, score
    out = np.array([[0, 10, 20, 30, 40, 0, 0.9], [0, 50, 60, 70, 80, 0, 0.1]], np.float32)
    boxes, scores, cls = decode_output(out, conf=0.25, iou=0.5)
    assert boxes.tolist() == [[10, 20, 30, 40]] and cls.tolist() == [0]
    assert scores.tolist() == pytest.approx([0.9])
    empty = decode_output(np.zeros((0, 7), np.float32), conf=0.25, iou=0.5)
    assert all(len(a) == 0 for a in empty)


def test_mock_blob_detector_is_deterministic():
    img = np.full((360, 640, 3), 200, np.uint8)
    img[200:230, 300:360] = 20
    img[50:52, 10:12] = 20   # too small
    d = MockDetector(mode="blob")
    dets = d.detect(img)
    assert dets == d.detect(img)
    assert len(dets) == 1 and dets[0].bbox_xyxy == (300, 200, 360, 230) and dets[0].cls == "D40"


def test_mock_fixed():
    d = MockDetector(mode="fixed", cls="D20", fixed_boxes=[[1, 2, 3, 4, 0.7]])
    assert d.detect(np.zeros((4, 4, 3), np.uint8)) == [Detection((1, 2, 3, 4), "D20", 0.7)]
