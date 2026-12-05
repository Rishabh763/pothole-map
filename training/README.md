# Training (Kaggle-ready notebooks)

Training needs a GPU and is kept out of the CPU stack. Each notebook runs top to bottom on a
Kaggle GPU notebook with Internet enabled (paths default to `/kaggle/working`).

| notebook | what it does | output |
|---|---|---|
| `01_train_yolo11s_rdd2022.ipynb` | downloads the India part of RDD2022 (all countries optional) from its official figshare record, converts VOC→YOLO (D00/D10/D20/D40), holds out a fixed India test split, trains YOLO11s, reports India mAP@50, exports ONNX | `best.pt`, `best.onnx` |
| `02_finetune_mumbai_hard_negatives.ipynb` | fine-tunes on your CVAT / Label Studio YOLO exports with 5 hard-negative classes (manhole, patch, shadow, speed_breaker, puddle), split by drive | Mumbai `best.onnx` + class list |
| `03_benchmark_detectron2_vs_yolo.ipynb` | your Detectron2 Faster R-CNN vs YOLO11s on the same test set with pycocotools: mAP@50 (all, D40) and FPS on GPU/CPU | `benchmark.md` metrics table |

Using the result in the app:

```yaml
# configs/default.yaml (or env POTHOLE__DETECT__...)
detect:
  backend: onnx
  weights: models/yolo11s_rdd.onnx
  class_names: [D00, D10, D20, D40]          # after notebook 02: add manhole, patch, shadow, speed_breaker, puddle
  keep_classes: [D00, D10, D20, D40]
```

Your existing Detectron2 model can be served directly with `detect.backend: detectron2`,
`detect.config_file` and `detect.weights` (requires installing detectron2 from source).

Approximate Kaggle run times (T4/P100): 01 India-only about 2-4 h (resume cell included for timeouts); 02 about 30-60 min per ~2k images; 03 about 1-1.5 h.

Licences: Ultralytics is AGPL-3.0 (or a commercial licence); weights you train with it inherit
those terms. Check the RDD2022 licence on figshare before redistributing data or derived
weights.

Metrics table (fill in after running notebook 03):

| model | device | mAP@50 (all) | AP@50 D40 | FPS |
|---|---|---|---|---|
| YOLO11s | GPU | | | |
| Faster R-CNN (Detectron2) | GPU | | | |
| YOLO11s ONNX Runtime | CPU | | | |
| Faster R-CNN (Detectron2) | CPU | | | |
