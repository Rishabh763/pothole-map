# Evaluation

Two layers are evaluated separately so errors can be attributed:

1. **Detector** (image level): mAP@50 for all classes and AP@50 for D40, plus FPS. See
   `training/03_benchmark_detectron2_vs_yolo.ipynb`.
2. **Map** (world level): did we put one pin per real defect, in the right place?
   `dedup_eval.py` scores a fused map against field ground truth;
   `synthetic_benchmark.py` checks the geometry and dedup stack on simulated drives.

## Synthetic benchmark (geometry + dedup only)

```bash
make db   # or any PostGIS 16
POTHOLE_TEST_DATABASE_URL=postgresql+psycopg://pothole:pothole@localhost:5432/pothole_test \
  python eval/synthetic_benchmark.py --noise 0,2,4 --drives 3 --potholes 12
```

12 potholes along 150 m of road, 3 passes per noise level, mock blob detector, 5 fps sampling,
independent per-fix Gaussian GPS noise, 5 m match radius. Result on the commit that added it:

| gps_noise_m | n_truth | n_pred | precision | recall | f1 | duplicate_rate | err_median_m | err_p90_m |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 12 | 12 | 1.0 | 1.0 | 1.0 | 0.0 | 0.329 | 0.855 |
| 2.0 | 12 | 12 | 1.0 | 1.0 | 1.0 | 0.0 | 1.28 | 1.951 |
| 4.0 | 12 | 13 | 0.6923 | 0.75 | 0.72 | 0.0769 | 2.32 | 3.523 |

At 4 m noise (common under Mumbai's tall buildings and flyovers) neighbouring potholes 6 m apart
start to merge or split. Real GPS error is correlated over seconds, which this simulation does
not model; field numbers below are the ones that count.

## Field ground truth protocol (Powai / IITB)

1. Pick a 2-5 km loop. Walk it and mark every distinct defect with a phone held **over** the
   defect (GPS averaged ~10 s), recording `lat,lon,class,notes` into `truth.csv`. Photograph
   each one.
2. Drive the loop at least 3 times (different days/times; include one at night if possible).
3. Export the map: `curl 'http://localhost:8000/api/potholes?bbox=...' > pred.geojson`.
4. `python eval/dedup_eval.py --pred pred.geojson --truth truth.csv --radius 5`.

Report precision, recall, duplicate rate and median/p90 localisation error with the drive
count and conditions (day/night/rain). Hand-checked walking GPS is itself 3-5 m accurate;
use the photos to resolve close pairs.
