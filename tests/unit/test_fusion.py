from datetime import UTC, datetime, timedelta

import pytest
from pothole.config import FusionCfg, RepairCfg, SeverityCfg
from pothole.fusion.cluster import Candidate, ObsIn, match, merge_position, observation_sigma
from pothole.fusion.repair import in_view
from pothole.fusion.severity import severity_label, severity_score
from pothole.fusion.visual import hist_similarity, phash_similarity
from pothole.geo.enu import haversine_m, offset_latlon

T = datetime(2026, 7, 14, tzinfo=UTC)
CFG = FusionCfg()
LAT, LON = 19.125, 72.91


def obs(e=0.0, n=0.0, heading=0.0, cls="D40", drive=2, **kw):
    lat, lon = offset_latlon(LAT, LON, e, n)
    return ObsIn(lat, lon, 4.0, heading, cls, 0.8, drive, T, T + timedelta(seconds=2), **kw)


def cand(pid, e=0.0, n=0.0, heading=0.0, cls="D40", **kw):
    lat, lon = offset_latlon(LAT, LON, e, n)
    return Candidate(pid, lat, lon, 3.0, heading, cls, **kw)


def test_matches_nearest_compatible():
    r = match(obs(1, 1), [cand(1, 0, 0), cand(2, 9, 0)], CFG)
    assert r.pothole_id == 1 and r.scores[1] > r.scores[2]


def test_far_or_blocked_or_crossing_creates_new():
    assert match(obs(), [cand(1, 20, 0)], CFG).pothole_id is None
    assert match(obs(), [cand(1, 0, 0, blocked=True)], CFG).pothole_id is None
    assert match(obs(heading=90), [cand(1, 0, 0, heading=0)], CFG).pothole_id is None


def test_opposite_direction_needs_same_road():
    same = match(obs(heading=180, edge_id="2-1-0"), [cand(1, heading=0, edge_id="1-2-0")], CFG)
    other = match(obs(heading=180, edge_id="7-8-0"), [cand(1, heading=0, edge_id="1-2-0")], CFG)
    assert same.pothole_id == 1 and other.pothole_id is None


def test_visual_similarity_breaks_ties():
    a = cand(1, 2, 0, phash="ffffffffffffffff")
    b = cand(2, -2, 0, phash="0000000000000000")
    r = match(obs(phash="ffffffffffffff00"), [a, b], CFG)
    assert r.pothole_id == 1


def test_merge_position_inverse_variance():
    lat, lon, _w, sigma = merge_position(LAT, LON, 1 / 4.0**2, *offset_latlon(LAT, LON, 0, 10), 4.0)
    assert haversine_m(LAT, LON, lat, lon) == pytest.approx(5.0, abs=0.01)
    assert sigma == pytest.approx(4.0 / 2**0.5)


def test_observation_sigma_grows_with_distance():
    assert observation_sigma(0, CFG) == CFG.gps_sigma_m
    assert observation_sigma(20, CFG) > observation_sigma(5, CFG)


def test_severity():
    cfg = SeverityCfg()
    big = severity_score("D40", 0.8, 0.9, 3, cfg)
    small = severity_score("D00", 0.05, 0.4, 1, cfg)
    assert severity_label(big, cfg) == "high" and severity_label(small, cfg) == "low"
    assert 0 <= small < big <= 1
    assert severity_score("D40", None, 0.9, 1, cfg) < severity_score("D40", 1.0, 0.9, 1, cfg)


def test_visual_helpers():
    assert phash_similarity("ffffffffffffffff", "ffffffffffffffff") == 1.0
    assert phash_similarity(None, "ff") is None
    assert hist_similarity([0.5, 0.5], [0.5, 0.5]) == pytest.approx(1.0)


def test_in_view_cone():
    cfg = RepairCfg()
    ahead = offset_latlon(LAT, LON, 0, 10)
    assert in_view(LAT, LON, 0, *ahead, cfg)
    assert not in_view(LAT, LON, 180, *ahead, cfg)           # behind
    assert not in_view(LAT, LON, 0, *offset_latlon(LAT, LON, 0, 30), cfg)   # too far
    assert not in_view(LAT, LON, 0, *offset_latlon(LAT, LON, 8, 5), cfg)    # outside FOV
