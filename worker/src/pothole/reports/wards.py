"""Ward boundaries: load from a GeoJSON file and tag potholes with their ward.

No ward dataset is bundled. Use an official BMC/MCGM ward boundary file you are allowed to
use, or OSM administrative boundaries; pass the property that holds the ward name
(e.g. ``--name-field name``). Potholes outside every polygon keep ``ward = NULL`` and appear
as "Unassigned" in the API and reports.
"""

from __future__ import annotations

import json
from pathlib import Path

from geoalchemy2.shape import from_shape
from shapely.geometry import MultiPolygon, Polygon, shape
from sqlalchemy import text
from sqlalchemy.orm import Session

from pothole.db.models import Ward


def load_wards_geojson(session: Session, path: str | Path, name_field: str = "name", replace: bool = True) -> int:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if replace:
        session.query(Ward).delete()
    n = 0
    for feat in data.get("features", []):
        name = (feat.get("properties") or {}).get(name_field)
        if not name:
            continue
        geom = shape(feat["geometry"])
        if isinstance(geom, Polygon):
            geom = MultiPolygon([geom])
        if not isinstance(geom, MultiPolygon):
            continue
        session.add(Ward(name=str(name), geom=from_shape(geom, srid=4326)))
        n += 1
    session.flush()
    session.execute(text("UPDATE potholes SET ward = NULL"))
    assign_wards(session)
    return n


def assign_wards(session: Session) -> int:
    res = session.execute(
        text(
            "UPDATE potholes p SET ward = w.name FROM wards w "
            "WHERE p.ward IS NULL AND ST_Contains(w.geom, p.geom)"
        )
    )
    return int(res.rowcount or 0)  # type: ignore[attr-defined]
