"""Online fusion of track observations into deduplicated potholes.

Each new observation (one track from one drive) is matched against existing potholes:

1. **Spatial gate**: candidates within ``search_radius_m`` (PostGIS ``ST_DWithin`` on
   geography).
2. **Exclusions**: a pothole that already has an observation from the *same drive* whose
   time span overlaps this track is a different object (both were visible at once).
3. **Direction gate**: headings within ``max_heading_diff_deg`` (same direction of travel), or,
   with ``allow_opposite_direction_same_road``, opposite headings on the same road (the
   reverse OSM edge or the same road name), since two-way roads are surveyed both ways.
4. **Score** = w_geo * exp(-d^2 / 2(sigma_obs^2 + sigma_pothole^2))
             + w_visual * appearance similarity (pHash + HSV histogram; 0.5 if unknown)
             + w_class * class compatibility.
   sigma_obs = sqrt(gps_sigma^2 + (range_sigma_frac * camera_distance)^2), so far-away
   projections are trusted less.
5. Best score >= ``match_threshold`` -> merge (inverse-variance weighted position update,
   class votes, severity refresh); otherwise create a new pothole.

The scoring is pure Python (``match``) so it is unit-testable without a database; ``fuse_drive``
is the PostGIS adapter used by the worker.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from pothole.config import FusionCfg, SeverityCfg
from pothole.fusion.severity import severity_label, severity_score
from pothole.fusion.visual import similarity
from pothole.geo.enu import angle_diff_deg, haversine_m

CRACKS = {"D00", "D10", "D20"}


@dataclass(slots=True)
class ObsIn:
    lat: float
    lon: float
    sigma_m: float
    heading_deg: float | None
    cls: str
    conf: float
    drive_id: int
    t_start: datetime
    t_end: datetime
    phash: str | None = None
    hist: list[float] | None = None
    edge_id: str | None = None
    road_name: str | None = None


@dataclass(slots=True)
class Candidate:
    pothole_id: int
    lat: float
    lon: float
    sigma_m: float
    heading_deg: float | None
    cls: str
    phash: str | None = None
    hist: list[float] | None = None
    edge_id: str | None = None
    road_name: str | None = None
    blocked: bool = False


@dataclass(slots=True)
class MatchResult:
    pothole_id: int | None
    score: float | None
    scores: dict[int, float] = field(default_factory=dict)


def observation_sigma(distance_m: float, cfg: FusionCfg) -> float:
    return math.hypot(cfg.gps_sigma_m, cfg.range_sigma_frac * distance_m)


def _reverse_edge(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    pa, pb = a.split("-"), b.split("-")
    return len(pa) >= 2 and len(pb) >= 2 and pa[0] == pb[1] and pa[1] == pb[0]


def class_compat(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if a in CRACKS and b in CRACKS:
        return 0.5
    return 0.2


def direction_ok(obs: ObsIn, cand: Candidate, cfg: FusionCfg) -> bool:
    if obs.heading_deg is None or cand.heading_deg is None:
        return True
    if angle_diff_deg(obs.heading_deg, cand.heading_deg) <= cfg.max_heading_diff_deg:
        return True
    if cfg.allow_opposite_direction_same_road and (
        angle_diff_deg(obs.heading_deg, (cand.heading_deg + 180.0) % 360.0) <= cfg.max_heading_diff_deg
    ):
        same_road = _reverse_edge(obs.edge_id, cand.edge_id) or obs.edge_id == cand.edge_id or (
            obs.road_name is not None and obs.road_name == cand.road_name
        )
        return same_road
    return False


def score(obs: ObsIn, cand: Candidate, cfg: FusionCfg) -> float | None:
    if cand.blocked:
        return None
    d = haversine_m(obs.lat, obs.lon, cand.lat, cand.lon)
    if d > cfg.search_radius_m or not direction_ok(obs, cand, cfg):
        return None
    var = obs.sigma_m**2 + cand.sigma_m**2
    geo = math.exp(-(d**2) / (2 * var))
    vis = similarity(obs.phash, obs.hist, cand.phash, cand.hist)
    return cfg.w_geo * geo + cfg.w_visual * (0.5 if vis is None else vis) + cfg.w_class * class_compat(obs.cls, cand.cls)


def match(obs: ObsIn, candidates: Sequence[Candidate], cfg: FusionCfg) -> MatchResult:
    scores = {c.pothole_id: s for c in candidates if (s := score(obs, c, cfg)) is not None}
    if not scores:
        return MatchResult(None, None, scores)
    pid = max(scores, key=lambda k: scores[k])
    if scores[pid] < cfg.match_threshold:
        return MatchResult(None, scores[pid], scores)
    return MatchResult(pid, scores[pid], scores)


def merge_position(
    lat: float, lon: float, weight: float, obs_lat: float, obs_lon: float, obs_sigma: float
) -> tuple[float, float, float, float]:
    """Inverse-variance weighted mean. Returns (lat, lon, new_weight, new_sigma)."""
    w = 1.0 / obs_sigma**2
    tot = weight + w
    return (lat * weight + obs_lat * w) / tot, (lon * weight + obs_lon * w) / tot, tot, 1.0 / math.sqrt(tot)


# --------------------------------------------------------------------------- DB adapter


def _candidates(session, obs: ObsIn, cfg: FusionCfg) -> list[Candidate]:  # type: ignore[no-untyped-def]
    from geoalchemy2.shape import to_shape
    from sqlalchemy import and_, exists, func, select

    from pothole.db.models import Observation, Pothole

    pt = func.ST_SetSRID(func.ST_MakePoint(obs.lon, obs.lat), 4326)
    overlap = exists().where(
        and_(
            Observation.pothole_id == Pothole.id,
            Observation.drive_id == obs.drive_id,
            Observation.t_start <= obs.t_end,
            Observation.t_end >= obs.t_start,
        )
    )
    rows = session.execute(
        select(Pothole, overlap.label("blocked")).where(
            Pothole.status != "false_positive",
            func.ST_DWithin(func.Geography(Pothole.geom), func.Geography(pt), cfg.search_radius_m),
        )
    ).all()
    out = []
    for p, blocked in rows:
        g = to_shape(p.geom)
        out.append(
            Candidate(
                p.id, g.y, g.x, p.sigma_m or cfg.gps_sigma_m, p.heading_deg, p.cls,
                p.phash, p.hist, p.edge_id, p.road_name, bool(blocked),
            )
        )
    return out


def fuse_observation(session, obs_row, cfg: FusionCfg, sev: SeverityCfg) -> tuple[int, bool]:  # type: ignore[no-untyped-def]
    """Attach one Observation row to a pothole (existing or new). Returns (pothole_id, created)."""
    from geoalchemy2.shape import from_shape, to_shape
    from shapely.geometry import Point
    from sqlalchemy import func, select

    from pothole.db.models import Observation, Pothole, PotholeEvent

    g = to_shape(obs_row.geom)
    obs = ObsIn(
        g.y, g.x, obs_row.sigma_m, obs_row.heading_deg, obs_row.cls, obs_row.max_conf, obs_row.drive_id,
        obs_row.t_start, obs_row.t_end, obs_row.phash, obs_row.hist, obs_row.edge_id, obs_row.road_name,
    )
    res = match(obs, _candidates(session, obs, cfg), cfg)
    created = res.pothole_id is None
    if created:
        w = 1.0 / obs.sigma_m**2
        p = Pothole(
            geom=from_shape(Point(obs.lon, obs.lat), srid=4326), cls=obs.cls, class_votes={obs.cls: obs.conf},
            max_conf=obs.conf, width_m=obs_row.width_m, area_m2=obs_row.area_m2, heading_deg=obs.heading_deg,
            pos_weight=w, sigma_m=obs.sigma_m, n_observations=0, n_drives=0, miss_count=0, status="open",
            phash=obs.phash, hist=obs.hist, best_crop_key=obs_row.crop_key, best_context_key=obs_row.context_key,
            edge_id=obs.edge_id, road_name=obs.road_name, first_seen=obs.t_start, last_seen=obs.t_end,
            last_checked=obs.t_end,
        )
        session.add(p)
        session.flush()
        session.add(PotholeEvent(pothole_id=p.id, drive_id=obs.drive_id, kind="created", detail={}))
    else:
        p = session.get(Pothole, res.pothole_id)
        pg = to_shape(p.geom)
        lat, lon, wsum, sigma = merge_position(pg.y, pg.x, p.pos_weight, obs.lat, obs.lon, obs.sigma_m)
        p.geom = from_shape(Point(lon, lat), srid=4326)
        p.pos_weight, p.sigma_m = wsum, sigma
        votes = dict(p.class_votes or {})
        votes[obs.cls] = votes.get(obs.cls, 0.0) + obs.conf
        p.class_votes = votes
        p.cls = max(votes, key=lambda c: votes[c])
        if obs.conf > p.max_conf:
            p.max_conf = obs.conf
            p.best_crop_key, p.best_context_key = obs_row.crop_key, obs_row.context_key
            p.phash, p.hist = obs.phash, obs.hist
        if obs_row.area_m2 is not None:
            p.area_m2 = max(p.area_m2 or 0.0, obs_row.area_m2)
            p.width_m = max(p.width_m or 0.0, obs_row.width_m or 0.0)
        p.edge_id = p.edge_id or obs.edge_id
        p.road_name = p.road_name or obs.road_name
        p.last_seen = max(p.last_seen, obs.t_end) if p.last_seen else obs.t_end
        p.last_checked = p.last_seen
        p.miss_count = 0
        kind = "observed"
        if p.status == "likely_repaired":
            p.status, p.repaired_at, kind = "open", None, "reopened"
        session.add(PotholeEvent(pothole_id=p.id, drive_id=obs.drive_id, kind=kind, detail={"score": res.score}))
    obs_row.pothole_id = p.id
    obs_row.match_score = res.score
    session.flush()
    p.n_observations = session.scalar(select(func.count()).where(Observation.pothole_id == p.id)) or 0
    p.n_drives = (
        session.scalar(select(func.count(func.distinct(Observation.drive_id))).where(Observation.pothole_id == p.id))
        or 0
    )
    p.severity_score = severity_score(p.cls, p.area_m2, p.max_conf, p.n_drives, sev)
    p.severity = severity_label(p.severity_score, sev)
    session.flush()
    return p.id, created


def fuse_drive(session, drive_id: int, cfg: FusionCfg, sev: SeverityCfg) -> dict[str, int]:  # type: ignore[no-untyped-def]
    from sqlalchemy import select

    from pothole.db.models import Observation

    rows = session.scalars(
        select(Observation)
        .where(Observation.drive_id == drive_id, Observation.pothole_id.is_(None))
        .order_by(Observation.t_start, Observation.id)
    ).all()
    created = merged = 0
    for r in rows:
        _, c = fuse_observation(session, r, cfg, sev)
        created += int(c)
        merged += int(not c)
    return {"created": created, "merged": merged}
