# Privacy

pothole-map records public streets, so footage inevitably contains people and vehicles.
The system is designed so that **identifiable images never leave the worker unblurred** and
raw footage does not linger. This page describes what the software does; it is not legal advice.

## What is collected

| Data | Where | Retention |
|---|---|---|
| Raw video + GPS track (.srt/.gpx) | object storage `raw/<drive>/` | deleted after processing by default (`ingest.delete_raw_after_processing: true`) |
| Pothole crop and context frame (JPEG) | object storage `crops/<drive>/` | kept; **faces and plates blurred** before upload |
| Detections, coordinates, coverage line | PostGIS | kept |
| Generated ward reports (PDF/CSV) | object storage `reports/` | kept |

No audio is used. The device id is whatever the uploader chooses (use a pseudonym).

## How blurring works

`worker/src/pothole/privacy/blur.py` runs every configured detector on the full frame and
applies a strong Gaussian blur to each (padded) box **before** cropping, encoding or upload:

* **Faces**: OpenCV `cv2.FaceDetectorYN` with the YuNet model from the
  [OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  (MIT licence). `scripts/download_models.sh` fetches it.
* **Licence plates**: by default the YOLOv9-t 640 plate detector from
  [open-image-models](https://github.com/ankandrew/open-image-models) (MIT licence, published
  as a release asset of that repository; its README reports mAP50 0.958 on its own test set,
  which is not Indian-specific). `scripts/download_models.sh` / `.ps1` fetch it. Any other
  single-class YOLO ONNX detector works too (`privacy.plate_model`); check the plate blur on
  your own footage with `pothole preview` before publishing reports. Keep `fail_closed: true`.
* Detectors are pluggable (`BoxDetector` protocol); a mock is used in tests.

`privacy.fail_closed: true` (default) makes the worker refuse to run if a configured
privacy model is missing, rather than silently storing unblurred images. Only the synthetic
demo (`make demo`) turns the detectors into mocks, because its frames contain no people.

The API serves only `crops/` and `reports/` objects; `raw/` is never exposed.

### Limits

Detectors miss things: small, distant, occluded or night-time faces and plates. Review crops
before publishing a report widely, and prefer framing that points the camera at the road
surface (lower pitch reduces how many people are in view). Reports should describe road
defects, not people or vehicles.

## India's Digital Personal Data Protection Act, 2023

The DPDP Act, 2023 governs processing of digital personal data in India; images in which a
person can be identified can be personal data. At a high level the project tries to follow the
Act's spirit through **purpose limitation** (footage is used only to find road defects),
**data minimisation** (only blurred crops and coordinates are kept), **storage limitation**
(raw video deleted after processing) and **security** (raw data private, API keys for writes).
Whether and how the Act applies to a particular deployment (for example a volunteer group
versus an organisation acting as a data fiduciary) depends on facts this project cannot
assess. Get qualified legal advice before running a public deployment, and check the rules
notified under the Act.
