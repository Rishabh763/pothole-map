#!/usr/bin/env bash
# Fetch openly licensed model and map files into ./models and ./data.
#  - YuNet face detector (OpenCV Zoo, MIT licence)
#  - YOLOv9-t licence-plate detector from open-image-models (MIT licence)
#  - BMC ward boundaries from DataMeet Municipal_Spatial_Data (CC BY 4.0)
# The road-damage detector is NOT downloaded: train/export it with training/01_*.ipynb and
# copy best.onnx to models/yolo11s_rdd.onnx. Windows: scripts/download_models.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models data/wards
fetch() {  # url dest
  [ -f "$2" ] && { echo "found $2"; return; }
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2" && echo "downloaded $2"
}
fetch https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
  models/face_detection_yunet_2023mar.onnx
fetch https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx \
  models/yolo-v9-t-640-license-plates-end2end.onnx
fetch https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Mumbai/BMC_Wards.geojson \
  data/wards/BMC_Wards.geojson
if python3 -c "import cv2" 2>/dev/null; then
  python3 - <<'PY'
import cv2
cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (320, 320))
print("YuNet OK")
PY
fi
[ -f models/yolo11s_rdd.onnx ] && echo "found models/yolo11s_rdd.onnx" \
  || echo "missing models/yolo11s_rdd.onnx: copy your trained best.onnx there (README: Models)"
