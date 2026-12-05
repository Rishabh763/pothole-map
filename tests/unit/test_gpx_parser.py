from datetime import UTC, datetime

from pothole.ingest.gpx_parser import parse_gpx


def test_parse_gpx_and_hdop_filter(fixtures):
    fixes = parse_gpx(fixtures / "gpx" / "powai_short.gpx")
    assert len(fixes) == 4
    assert fixes[0].time == datetime(2026, 7, 14, 2, 45, 2, tzinfo=UTC)
    assert fixes[0].hdop == 1.2 and fixes[0].alt_m == 32.5
    assert len(parse_gpx(fixtures / "gpx" / "powai_short.gpx", max_hdop=5.0)) == 3
