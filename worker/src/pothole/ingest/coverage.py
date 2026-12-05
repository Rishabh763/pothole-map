"""Coverage track: where the camera actually looked, used for km-surveyed stats and repair checks."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

from shapely.geometry import LineString

from pothole.geo.enu import haversine_m
from pothole.ingest.types import FramePose


@dataclass(slots=True)
class CoverageTrack:
    line: LineString            # lon/lat, EPSG:4326
    headings: list[float]       # per vertex
    times: list[float]          # per vertex, unix seconds
    length_m: float


def build_coverage(poses: Sequence[FramePose], min_spacing_m: float = 2.0) -> list[CoverageTrack]:
    """Split poses into continuous runs (break on time gaps > 5 s) and thin vertices."""
    tracks: list[CoverageTrack] = []
    run: list[FramePose] = []

    def flush() -> None:
        if len(run) < 2:
            return
        pts = [run[0]]
        for p in run[1:-1]:
            if haversine_m(pts[-1].lat, pts[-1].lon, p.lat, p.lon) >= min_spacing_m:
                pts.append(p)
        pts.append(run[-1])
        if len(pts) < 2:
            return
        length = sum(haversine_m(a.lat, a.lon, b.lat, b.lon) for a, b in itertools.pairwise(pts))
        tracks.append(
            CoverageTrack(
                LineString([(p.lon, p.lat) for p in pts]),
                [p.heading_deg for p in pts],
                [p.time.timestamp() for p in pts],
                length,
            )
        )

    for p in poses:
        if run and (p.time - run[-1].time).total_seconds() > 5.0:
            flush()
            run = []
        run.append(p)
    flush()
    return tracks


def store_coverage(session, drive_id: int, tracks: Sequence[CoverageTrack]) -> float:  # type: ignore[no-untyped-def]
    """Persist coverage tracks in PostGIS; returns total length in metres."""
    from geoalchemy2.shape import from_shape

    from pothole.db.models import Coverage

    total = 0.0
    for t in tracks:
        session.add(
            Coverage(
                drive_id=drive_id,
                geom=from_shape(t.line, srid=4326),
                headings=t.headings,
                times=t.times,
                length_m=t.length_m,
            )
        )
        total += t.length_m
    return total
