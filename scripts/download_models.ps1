# Windows version of scripts/download_models.sh. Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1
# Fetches the YuNet face model (MIT), the open-image-models YOLOv9-t plate model (MIT) and
# BMC ward boundaries from DataMeet (CC BY 4.0). The road-damage model is your own
# best.onnx from training/01_*.ipynb, copied to models\yolo11s_rdd.onnx.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # PowerShell 5 downloads are very slow with the progress bar
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path models, data\wards, data\osm, data\videos | Out-Null
$files = @(
  @("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "models\face_detection_yunet_2023mar.onnx"),
  @("https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx",
    "models\yolo-v9-t-640-license-plates-end2end.onnx"),
  @("https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Mumbai/BMC_Wards.geojson",
    "data\wards\BMC_Wards.geojson")
)
foreach ($f in $files) {
  if (Test-Path $f[1]) { Write-Host "found $($f[1])"; continue }
  Invoke-WebRequest -Uri $f[0] -OutFile "$($f[1]).part" -UseBasicParsing
  Move-Item "$($f[1]).part" $f[1]
  Write-Host "downloaded $($f[1])"
}
if (Test-Path models\yolo11s_rdd.onnx) { Write-Host "found models\yolo11s_rdd.onnx" }
else { Write-Host "missing models\yolo11s_rdd.onnx: copy your trained best.onnx there" -ForegroundColor Yellow }
