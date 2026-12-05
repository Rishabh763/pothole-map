"""Snap potholes to the OSM drive network with heading-aware matching (OSMnx 2.x).

``ox.distance.nearest_edges`` only returns the single nearest edge, which on divided roads
or near junctions is often the wrong carriageway/road. We therefore query every edge within
``max_distance_m`` (shapely STRtree in UTM 43N, EPSG:32643, which covers Mumbai), compute the
edge's *local* bearing at the closest point, and keep the nearest edge whose bearing matches
the vehicle heading within ``max_bearing_diff_deg``. OSMnx represents two-way streets as two
directed edges with reversed geometry, so the matching direction wins naturally; with
``two_way_either_direction`` a non-oneway edge also matches the opposite heading.

Graph sources (cached to ``graph_path`` as GraphML):
  * ``ox.graph_from_place(place, network_type="drive")`` (Overpass API), or
  * ``ox.graph_from_xml(path)`` for an offline .osm extract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import LineString, Point

from pothole.geo.enu import angle_diff_deg
from pothole.logging import get_logger

log = get_logger(__name__)
UTM_EPSG = 32643  # WGS 84 / UTM zone 43N


@dataclass(frozen=True, slots=True)
class SnapResult:
    edge_id: str
    road_name: str | None
    distance_m: float
    edge_bearing_deg: float
    bearing_diff_deg: float
    highway: str | None


def _first(v: Any) -> Any:
    if isinstance(v, list):
        return v[0] if v else None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _as_bool(v: Any) -> bool:
    v = _first(v)
    if isinstance(v, str):
        return v.lower() in ("true", "yes", "1")
    return bool(v) if v is not None else False


def load_or_download_graph(graph_path: str | Path, place: str, network_type: str = "drive"):  # type: ignore[no-untyped-def]
    import osmnx as ox

    p = Path(graph_path)
    if p.exists():
        return ox.io.load_graphml(p)
    log.info("downloading_osm_graph", place=place, network_type=network_type)
    G = ox.graph_from_place(place, network_type=network_type)
    p.parent.mkdir(parents=True, exist_ok=True)
    ox.io.save_graphml(G, p)
    return G


class RoadSnapper:
    def __init__(
        self, G: Any, max_distance_m: float = 25.0, max_bearing_diff_deg: float = 45.0,
        two_way_either_direction: bool = True,
    ) -> None:
        import osmnx as ox

        self.max_distance_m = max_distance_m
        self.max_bearing_diff = max_bearing_diff_deg
        self.either = two_way_either_direction
        self._fwd = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
        edges = ox.convert.graph_to_gdfs(G, nodes=False, edges=True, fill_edge_geometry=True)
        self._ids: list[str] = []
        self._lines: list[LineString] = []
        self._meta: list[dict[str, Any]] = []
        for (u, v, k), row in edges.iterrows():
            geom = row["geometry"]
            if geom is None or geom.is_empty:
                continue
            self._ids.append(f"{u}-{v}-{k}")
            self._lines.append(shapely.transform(geom, self._fwd.transform, interleaved=False))
            self._meta.append(
                {
                    "name": _first(row.get("name")) or _first(row.get("ref")),
                    "oneway": _as_bool(row.get("oneway")),
                    "highway": _first(row.get("highway")),
                }
            )
        self._tree = STRtree(self._lines)

    @classmethod
    def from_settings(cls, snap_cfg, graph_path: Path) -> RoadSnapper:  # type: ignore[no-untyped-def]
        G = load_or_download_graph(graph_path, snap_cfg.place, snap_cfg.network_type)
        return cls(G, snap_cfg.max_distance_m, snap_cfg.max_bearing_diff_deg, snap_cfg.two_way_either_direction)

    @staticmethod
    def _local_bearing(line: LineString, s: float) -> float:
        a = line.interpolate(max(0.0, s - 1.0))
        b = line.interpolate(min(line.length, s + 1.0))
        dx, dy = b.x - a.x, b.y - a.y
        return math.degrees(math.atan2(dx, dy)) % 360.0

    def snap(self, lat: float, lon: float, heading_deg: float | None) -> SnapResult | None:
        x, y = self._fwd.transform(lon, lat)
        pt = Point(x, y)
        idxs = self._tree.query(pt.buffer(self.max_distance_m))
        best: SnapResult | None = None
        for i in np.atleast_1d(idxs):
            line = self._lines[int(i)]
            dist = line.distance(pt)
            if dist > self.max_distance_m:
                continue
            bearing = self._local_bearing(line, line.project(pt))
            meta = self._meta[int(i)]
            if heading_deg is None:
                diff = 0.0
            else:
                diff = angle_diff_deg(heading_deg, bearing)
                if self.either and not meta["oneway"]:
                    diff = min(diff, angle_diff_deg(heading_deg, (bearing + 180.0) % 360.0))
                if diff > self.max_bearing_diff:
                    continue
            if best is None or dist < best.distance_m - 1e-9 or (
                abs(dist - best.distance_m) <= 1e-9 and diff < best.bearing_diff_deg
            ):
                best = SnapResult(self._ids[int(i)], meta["name"], float(dist), bearing, diff, meta["highway"])
        return best
