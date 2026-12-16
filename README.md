# pothole-map

Turn phone dashcam video + GPS into a **deduplicated, privacy-safe, continuously updated pothole
map of Mumbai**, with repair tracking and ward-wise reports ready to file with the BMC.

```
phone video (.mp4) + GPS (.srt from Open Camera, or .gpx)
   │  upload (API / CLI)                                     ┌──────────────┐
   ▼                                                         │  React map   │
 ingest ─► detect ─► ByteTrack ─► geolocate ─► snap to OSM ─► fuse ─► repair ─► PostGIS ─► API ─►│  + reports   │
 (sync,     (YOLO     (per-track   (ground-     (heading-     (GPS +   (missed on     (FastAPI)   └──────────────┘
 heading,   ONNX /    best frame,  plane        aware edge    visual   later drives
 speed)     Detectron2) nearest obs) projection)  match)       dedup)   → likely_repaired)
                         │
                         └─► face/plate blur ─► crops in S3 (MinIO / R2); raw video deleted
```

Everything except model training runs on CPU via `docker compose`. Training lives in
Kaggle-ready notebooks under [`training/`](training/).

## Quick start

```bash
cp .env.example .env              # set POTHOLE_API_KEY etc.
make demo                         # builds the stack, uploads 3 synthetic drives (mock detector)
open http://localhost:8080        # map; API docs at http://localhost:8000/docs
```

Real footage (step-by-step Windows guide for a first Powai drive: [docs/first-survey.md](docs/first-survey.md)):

```bash
make models                       # face + plate blur models, BMC ward boundaries; add your road-damage ONNX to models/
cp configs/device.example.yaml configs/device.yaml   # then calibrate (below)
pothole fetch-roads --bbox 72.88,19.10,72.94,19.15    # cache OSM roads (Powai), or --place / --osm-xml
pothole load-wards data/wards/BMC_Wards.geojson --name-field name
pothole preview VID_20260714.mp4  # annotated MP4 + CSV of detections, no database needed
make up
curl -H "X-API-Key: $POTHOLE_API_KEY" -F video=@VID_20260714.mp4 -F gps=@VID_20260714.srt \
     -F device_id=my-phone http://localhost:8000/api/drives
```

Recording tips: Open Camera → Settings → Video → **Video subtitles: On** (with location
permission) writes a per-second `.srt` next to each video. Mount the phone on the windscreen,
landscape, looking at the road ahead, and keep the mount fixed between calibration and drives.

## Repo layout

| path | contents |
|---|---|
| `worker/src/pothole/ingest` | `srt_parser.py` (Open Camera + variants), `gpx_parser.py`, `sync.py` (frame↔GPS, heading smoothing, drop rules), `coverage.py`, `video.py` (ffprobe) |
| `worker/src/pothole/privacy` | `blur.py`: pluggable face (YuNet) and plate (ONNX YOLO) detectors, fail-closed |
| `worker/src/pothole/detect` | `base.py` protocol, `yolo.py` (onnxruntime + Ultralytics), `detectron2_backend.py`, `mock.py` |
| `worker/src/pothole/track` | ByteTrack (`trackers` package) + per-track aggregation |
| `worker/src/pothole/geo` | `projection.py` (ground plane), `calibrate.py`, `snap.py` (OSMnx), `enu.py` |
| `worker/src/pothole/fusion` | `cluster.py` (dedup), `visual.py`, `severity.py`, `repair.py` |
| `worker/src/pothole/reports` | ward PDF/CSV (ReportLab), ward boundary loading |
| `worker/src/pothole/queue.py` | Postgres job queue: `FOR UPDATE SKIP LOCKED`, leases, retries with backoff, dead letter |
| `api/` | FastAPI: uploads, GeoJSON, stats, reports, media |
| `web/` | React + Vite + TypeScript + react-leaflet map |
| `training/` | Kaggle notebooks: RDD2022 YOLO11s, Mumbai fine-tune with hard negatives, Detectron2 vs YOLO benchmark |
| `eval/` | map-level evaluation (dedup precision/recall, localisation error) |
| `configs/` | `default.yaml` (every setting), device calibration files |
| `tests/` | unit tests + PostGIS integration tests, including a synthetic multi-drive end-to-end test |

## How it works

**Ingest.** `srt_parser` reads Open Camera's format (verified against its source:
`date time` line, then `lat, lon[, altitude][, compass°]`, decimal or DMS, locale decimal
commas) plus generic dashcam variants. Open Camera writes local time without a zone, so
`ingest.timezone` (default Asia/Kolkata) is applied; video start = SRT wall time − subtitle
offset, falling back to ffprobe `creation_time`. Frames are sampled at `ingest.sample_fps`
(default 5), positions interpolated linearly, heading derived from fixes with a circular mean
over 3 s (the SRT compass is phone orientation, not travel direction), and frames dropped when
speed < 2 km/h, the GPS gap > 3 s, or outside the track.

**Detection and tracking.** Backends return `Detection(bbox_xyxy, cls ∈ {D00,D10,D20,D40}, conf)`;
labels outside the keep list (hard negatives such as manholes) are dropped. ByteTrack now
lives in Roboflow's `trackers` package (`supervision` 0.32 removed `sv.ByteTrack`); we use DIoU
association because at 5 fps an approaching pothole's boxes often don't overlap. Per track we
keep max confidence, majority class, the best frame (largest box, used for the photo) and the
nearest observation (largest bbox bottom y, used for geolocation).

**Geolocation.** Flat ground plane: `alpha = pitch + atan((v − cy)/fy)`,
`d = h / tan(alpha)`, `x = d (u − cx)/fx`, rotated by heading and offset in a local ENU plane.
Bottom corners give width, the top edge gives length, area ≈ ellipse. `snap.py` matches the
nearest OSM edge whose local bearing agrees with the heading (±45°).

**Fusion (dedup across frames and drives).** Each track is matched to existing potholes within
12 m using a score of Gaussian distance (σ grows with camera distance), pHash + colour-histogram
similarity and class compatibility, gated by direction of travel (opposite directions allowed
on the same road). Tracks that coexisted in time in one drive can never merge. Positions are
inverse-variance averaged. *Spec note:* the original spec was cut off at "match each new track
to…"; this is the implemented reading. Thresholds live in `configs/default.yaml → fusion`.

**Repair tracking.** After each drive, open potholes that were in the camera's view cone
(3–15 m ahead, ±30°) but not re-detected get a miss; two misses → `likely_repaired`; a new
sighting reopens. A volunteer can set `repaired` / `false_positive` via the API.

**Severity.** Heuristic score from class, estimated area, confidence and number of confirming
drives → low/medium/high (`severity` config). Calibrate against field measurements later.

**Reports.** `POST /api/reports {"ward": "S"}` → PDF + CSV per ward: blurred photo, context
frame, coordinates, Google Maps link, road, severity, size, dates and a paste-ready complaint
text. Complaint channels listed in the PDF come from `reports.complaint_channels` (currently the
BMC *Pothole QuickFix* app and the BMC WhatsApp chatbot, as reported by the
[Free Press Journal, June 2025](https://www.freepressjournal.in/mumbai/mumbai-news-bmc-launches-pothole-quickfix-app-and-whatsapp-chatbot-for-faster-road-repair-complaints);
verify before filing). Ward polygons are not committed: `make models` (or
`scripts/download_models.ps1`) downloads DataMeet's BMC ward GeoJSON (CC BY 4.0, 24 wards), loaded
with `pothole load-wards data/wards/BMC_Wards.geojson --name-field name`; potholes outside
polygons are "Unassigned". Credit "BMC ward boundaries: DataMeet India community, CC BY 4.0"
when sharing maps or reports.

## Calibration

```bash
pothole calibrate --images 'calib/*.jpg' --pattern 9x6 --square-mm 25 \
    --height-m 1.25 --horizon-v 470 --out configs/device.yaml
```

Shoot the checkerboard at the video resolution. Measure the lens height above the road.
Pitch: pass `--pitch-rad`, or `--horizon-v` = the image row where the road's vanishing point sits
on a straight flat road. Per-phone files go in `configs/devices/<device_id>.yaml`.

No checkerboard yet: `pothole calibrate --hfov-deg 66 --size 1920x1080 --height-m 1.2 --horizon-v 470`
builds the intrinsics from the camera's horizontal field of view instead (rougher sizes, fine for
positions). `pothole preview` draws the horizon implied by the calibration and the distance to
each detection, so you can check it on a test clip.

## Configuration

All settings are in `configs/default.yaml`; override any key with env vars
`POTHOLE__SECTION__KEY` (e.g. `POTHOLE__INGEST__SAMPLE_FPS=3`) or layer a YAML via
`POTHOLE_CONFIG`. Production storage on Cloudflare R2:
`POTHOLE__STORAGE__ENDPOINT_URL=https://<account_id>.r2.cloudflarestorage.com`, `REGION=auto`,
plus an R2 access key pair.

## Models

| file | used for | source |
|---|---|---|
| `models/yolo11s_rdd.onnx` | road damage | train with `training/01_*.ipynb` (RDD2022), optionally `02_*` (Mumbai) |
| `models/face_detection_yunet_2023mar.onnx` | face blur | `make models` (OpenCV Zoo, MIT) |
| `models/yolo-v9-t-640-license-plates-end2end.onnx` | plate blur | `make models` ([open-image-models](https://github.com/ankandrew/open-image-models), MIT) |
| `data/wards/BMC_Wards.geojson` | ward assignment | `make models` ([DataMeet Municipal_Spatial_Data](https://github.com/datameet/Municipal_Spatial_Data), CC BY 4.0) |

Your existing Detectron2 RDD2020 model works too: `detect.backend: detectron2`.

## Development

```bash
make venv && make db
make lint typecheck test       # ruff, mypy, pytest (unit + PostGIS integration)
make test-web                  # tsc + vitest
python eval/synthetic_benchmark.py
```

Pinned versions (checked December 2026): Python 3.11, FastAPI 0.165.2, SQLAlchemy 2.1.10,
GeoAlchemy2 0.21.0, Alembic 1.20.1, psycopg 3.3.9, supervision 0.32.3, trackers 2.7.1,
OSMnx 2.1.2, onnxruntime 1.32.0, OpenCV 5.1, Ultralytics 8.4.227 (optional), PostGIS 16-3.5,
React 19.3, react-leaflet 5.0, Leaflet 1.9.4, Vite 8. MinIO's upstream images were discontinued
in late 2025; compose uses the community build `pgsty/minio`.

## Proof line

The `/api/stats` endpoint and the map header produce the line:
*"Mapped N open defects across X km of Mumbai roads"*; add "report shared with ⟨ward/civic
group⟩" once you've filed it.

## Licence

MIT for this code. Ultralytics (optional, used for training/export) is AGPL-3.0; check RDD2022's
licence before redistributing data or weights. See [PRIVACY.md](PRIVACY.md) before deploying.
