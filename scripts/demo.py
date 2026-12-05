"""Generate synthetic drives and upload them to a running stack (make demo).

Usage: python scripts/demo.py [--api http://localhost:8000] [--key change-me]
Creates two passes over the same two synthetic potholes near Powai plus one clean pass, so
the map shows deduplicated potholes seen on two drives and the repair counter ticking.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import httpx
from pothole.synthetic import SyntheticDrive


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--key", default="change-me")
    a = ap.parse_args()
    base = SyntheticDrive()
    truth = [(*base.point_ahead(40, -0.8), 0.4), (*base.point_ahead(70, 1.0), 0.5)]
    drives = [SyntheticDrive(potholes=truth, seed=1), SyntheticDrive(potholes=truth, seed=2, gps_noise_m=1.5),
              SyntheticDrive(potholes=truth[:1], seed=3)]
    with tempfile.TemporaryDirectory() as td:
        for i, d in enumerate(drives):
            v, g = d.write(Path(td), f"demo{i}")
            with open(v, "rb") as fv, open(g, "rb") as fg:
                r = httpx.post(f"{a.api}/api/drives", headers={"X-API-Key": a.key},
                               files={"video": (v.name, fv, "video/mp4"), "gps": (g.name, fg, "text/plain")},
                               data={"device_id": "synthetic"}, timeout=120)
            r.raise_for_status()
            did = r.json()["drive_id"]
            for _ in range(120):
                st = httpx.get(f"{a.api}/api/drives/{did}").json()
                if st["status"] in ("done", "failed"):
                    break
                time.sleep(1)
            print(f"drive {did}: {st['status']} {st.get('stats', {}).get('fusion')}")
    print(httpx.get(f"{a.api}/api/stats").json())


if __name__ == "__main__":
    main()
