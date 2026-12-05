#!/usr/bin/env bash
# Fetch openly licensed model files into ./models.
#  - YuNet face detector (OpenCV Zoo, MIT licence)
# The road-damage detector and the licence-plate detector are NOT downloaded: train/export
# them with the notebooks in training/ (or point POTHOLE__DETECT__WEIGHTS / plate_model at
# your own ONNX files). See README "Models" and PRIVACY.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
YUNET=models/face_detection_yunet_2023mar.onnx
if [ ! -f "$YUNET" ]; then
  curl -fL --retry 3 -o "$YUNET" \
    https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
fi
python3 - <<'PY'
import cv2
d = cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (320, 320))
print("YuNet OK")
PY
for f in models/yolo11s_rdd.onnx models/license_plate_detector.onnx; do
  [ -f "$f" ] && echo "found $f" || echo "missing $f (see README: Models)"
done
