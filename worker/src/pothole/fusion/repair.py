"""Repair tracking: notice potholes that a later drive should have seen but did not.

After a drive is fused, every open pothole near its coverage track is checked against the
coverage vertices (position + heading). If at some vertex the pothole lay in front of the
camera, between ``min_view_distance_m`` and ``max_view_distance_m`` and inside
``half_fov_deg``, the drive *could* have seen it. Not matched by that drive -> one miss.
After ``misses_to_repaired`` drives in a row miss it, status becomes ``likely_repaired``
(a human can confirm ``repaired`` via the API). Any new sighting reopens it (see cluster.py).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime

from pothole.config import RepairCfg
from pothole.geo.enu import to_enu
from pothole.geo.projection import enu_to_vehicle


def in_view(
    cam_lat: float, cam_lon: float, heading_deg: float, lat: float, lon: float, cfg: RepairCfg
) -> bool:
    e, n = to_enu(cam_lat, cam_lon, lat, lon)
    fwd, right = enu_to_vehicle(e, n, heading_deg)
    if not (cfg.min_view_distance_m <= fwd <= cfg.max_view_distance_m):
        return False
    return abs(math.degrees(math.atan2(right, fwd))) <= cfg.half_fov_deg


def was_visible(
    poses: Sequence[tuple[float, float, float]], lat: float, lon: float, cfg: RepairCfg
) -> bool:
    """poses: (lat, lon, heading) samples along the drive."""
    return any(in_view(pl, plo, h, lat, lon, cfg) for pl, plo, h in poses)


def update_repairs(session, drive_id: int, cfg: RepairCfg) -> dict[str, int]:  # type: ignore[no-untyped-def]
    from geoalchemy2.shape import to_shape
    from sqlalchemy import func, select

    from pothole.db.models import Coverage, Observation, Pothole, PotholeEvent

    covs = session.scalars(select(Coverage).where(Coverage.drive_id == drive_id)).all()
    if not covs:
        return {"checked": 0, "missed": 0, "likely_repaired": 0}
    poses: list[tuple[float, float, float]] = []
    for c in covs:
        line = to_shape(c.geom)
        for (lon, lat), h in zip(line.coords, c.headings, strict=False):
            poses.append((lat, lon, h))
    seen = set(
        session.scalars(
            select(Observation.pothole_id).where(Observation.drive_id == drive_id, Observation.pothole_id.is_not(None))
        ).all()
    )
    cov_union = select(func.ST_Collect(Coverage.geom)).where(Coverage.drive_id == drive_id).scalar_subquery()
    near = session.scalars(
        select(Pothole).where(
            Pothole.status.in_(["open", "likely_repaired"]),
            func.ST_DWithin(func.Geography(Pothole.geom), func.Geography(cov_union), cfg.max_view_distance_m + 5),
        )
    ).all()
    checked = missed = repaired = 0
    now = datetime.now(UTC)
    for p in near:
        if p.id in seen:
            continue
        g = to_shape(p.geom)
        if not was_visible(poses, g.y, g.x, cfg):
            continue
        checked += 1
        p.miss_count = (p.miss_count or 0) + 1
        p.last_checked = now
        missed += 1
        session.add(PotholeEvent(pothole_id=p.id, drive_id=drive_id, kind="missed", detail={"miss_count": p.miss_count}))
        if p.status == "open" and p.miss_count >= cfg.misses_to_repaired:
            p.status, p.repaired_at = "likely_repaired", now
            repaired += 1
            session.add(PotholeEvent(pothole_id=p.id, drive_id=drive_id, kind="likely_repaired", detail={}))
    session.flush()
    return {"checked": checked, "missed": missed, "likely_repaired": repaired}
