# First survey run (Windows, PowerShell)

From a clean checkout to a ward report for one Powai drive, using the YOLO11s model trained in
`training/01_*.ipynb`. Everything runs in Docker Desktop on the CPU; no Python install is needed
on Windows. Commands assume PowerShell in the repo root (`D:\Projects\pothole-map`).

## 1. Models, wards and settings (once)

```powershell
# your trained detector (notebook 01 exports a plain 640x640 ONNX: classes D00, D10, D20, D40)
New-Item -ItemType Directory -Force models | Out-Null
Copy-Item C:\Users\91773\Downloads\yolo11s\run_output\runs\yolo11s_rdd2022\weights\best.onnx models\yolo11s_rdd.onnx

# face blur (YuNet), plate blur (open-image-models YOLOv9-t) and BMC ward boundaries
powershell -ExecutionPolicy Bypass -File scripts\download_models.ps1

Copy-Item .env.example .env        # then edit POTHOLE_API_KEY to a long random string
docker compose up -d --build       # db, MinIO, API, worker, web map on http://localhost:8080
```

`.env.example` already sets `POTHOLE_DETECT_BACKEND=onnx`; without a `.env` the stack falls back
to the mock detector.

```powershell
# road graph for Powai / IITB / Saki Vihar / Chandivali (cached in data\osm)
docker compose run --rm worker pothole fetch-roads --bbox 72.88,19.10,72.94,19.15
# ward polygons (DataMeet, CC BY 4.0). Powai is ward S; the Saki Vihar Road side is ward L.
docker compose run --rm worker pothole load-wards data/wards/BMC_Wards.geojson --name-field name
```

The DataMeet file has 24 wards and predates recent ward splits elsewhere in the city; S and L
cover the Powai survey area.

## 2. Phone and mount

* **Open Camera** (Android): Settings → Video settings → *Video subtitles* **On**, location
  permission granted, 1920×1080, 30 fps. Each video then gets a `.srt` with one GPS fix per second.
* Landscape, windscreen mount, lens just below the rear-view mirror, looking at the road ahead
  with the horizon around the upper third of the frame. Keep the mount fixed after step 3.
* Keep the phone on charge and out of direct sun; disable auto-rotation and screen timeout.

## 3. Calibrate (quick, no checkerboard)

1. Record a 20 s clip on a straight, flat road with the final mount. Copy `VID_….mp4` and its
   `.srt` to `data\videos\`.
2. Grab a frame and find the vanishing point of the road edges:
   ```powershell
   docker compose run --rm worker ffmpeg -loglevel error -ss 10 -i data/videos/VID_test.mp4 -frames:v 1 data/videos/test_frame.png
   ```
   Open `data\videos\test_frame.png` in Paint, point at where the lane lines meet, and read the
   second number (the row, `y`) in the bottom status bar.
3. Measure the lens height above the road in metres (about 1.2 m in a hatchback).
4. Write the calibration. `--hfov-deg` is the horizontal field of view of the phone's main
   camera in 16:9 video, typically 60-70 degrees; 66 is a reasonable start.
   ```powershell
   docker compose run --rm worker pothole calibrate --hfov-deg 66 --size 1920x1080 --height-m 1.2 --horizon-v 470 --out data/device.yaml
   Copy-Item data\device.yaml configs\device.yaml
   ```

A checkerboard calibration (README → Calibration) is more accurate for pothole sizes; the quick
one is enough for positions and deduplication.

## 4. Check the detector on the test clip

```powershell
docker compose run --rm worker pothole preview data/videos/VID_test.mp4
```

This writes `data\videos\VID_test_preview.mp4` (open in VLC) and a `.csv` with every detection.
Check that:

* the green **horizon line** sits on the road's vanishing point (if not, adjust `--horizon-v`);
* the distance shown next to a box is roughly right (pace one out once if you can);
* faces and number plates are blurred;
* the boxes are on real damage. Too many false boxes (shadows, patches, manholes): rerun with
  `--conf 0.35` and, if that looks better, set `POTHOLE_DETECT_CONF=0.35` in `.env` and run
  `docker compose up -d` again.

The model was trained on RDD2022 India (pothole AP50 0.39 on the held-out India test set), so
expect misses and some false positives on Mumbai footage; the per-road photos in the report let
you review each one before filing.

## 5. Survey drive

* Daylight, dry roads for the first run; 20-30 km/h; drive each road once in each direction if
  you can (a second pass confirms potholes and improves positions).
* Suggested first loop (about 10-12 km): Hiranandani Gardens (Central Avenue, Orchard Avenue),
  Adi Shankaracharya Marg (JVLR) from Powai Lake to the IIT main gate, Saki Vihar Road to
  Chandivali, back via Chandivali Farm Road. IIT Bombay's internal roads are not BMC roads: map
  them if you like, but leave them out of BMC complaints.
* Stop recording when parked: frames below 2 km/h are dropped anyway, and shorter files upload
  faster. Each video needs its own `.srt`.

## 6. Upload, map, report

```powershell
$key = "<POTHOLE_API_KEY from .env>"
curl.exe -H "X-API-Key: $key" -F video=@data/videos/VID_20261220_101500.mp4 -F gps=@data/videos/VID_20261220_101500.srt -F device_id=my-phone http://localhost:8000/api/drives
docker compose logs -f worker      # wait for drive_processed (a 20 min drive takes roughly 10-20 min on a laptop CPU)
```

Open http://localhost:8080 for the map. Review every pothole photo there first and mark false
positives (the id is in the pothole's popup and in `/api/potholes`):

```powershell
$h = @{ "X-API-Key" = $key }
Invoke-RestMethod -Method Patch -Uri http://localhost:8000/api/potholes/12 -Headers $h -ContentType "application/json" -Body '{"status": "false_positive", "note": "manhole"}'
```

Then make the ward report and download it:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/reports -Headers $h -ContentType "application/json" -Body '{"ward": "S"}'
Invoke-RestMethod http://localhost:8000/api/reports      # note the newest report id once it is ready
curl.exe -o ward_S.pdf http://localhost:8000/api/reports/1/pdf
``` Raw video is deleted from storage after processing; keep your own copy on the
PC if you want to re-run it with a better model later.
