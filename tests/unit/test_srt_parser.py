from datetime import UTC, datetime

import pytest
from pothole.ingest.srt_parser import (
    derive_video_start,
    entries_to_fixes,
    parse_datetime,
    parse_gps_line,
    parse_srt,
    parse_srt_text,
)


def test_open_camera_default(fixtures):
    es = parse_srt(fixtures / "srt" / "opencamera_default.srt")
    assert len(es) == 4
    e = es[1]
    assert e.start_s == 1.0 and e.end_s == pytest.approx(1.999)
    assert (e.lat, e.lon) == (19.13296, 72.9148)
    assert e.alt_m == 32.4 and e.compass_deg == 213
    assert e.wall_time == datetime(2026, 7, 14, 8, 15, 3)


def test_video_start_is_derived_in_ist(fixtures):
    es = parse_srt(fixtures / "srt" / "opencamera_default.srt")
    start = derive_video_start(es, "Asia/Kolkata")
    assert start == datetime(2026, 7, 14, 2, 45, 2, tzinfo=UTC)
    fixes = entries_to_fixes(es, start)
    assert [f.video_offset_s for f in fixes] == [0, 1, 2, 3]
    assert fixes[3].time == datetime(2026, 7, 14, 2, 45, 5, tzinfo=UTC)


def test_dms_crlf_bom_12h(fixtures):
    es = parse_srt(fixtures / "srt" / "opencamera_dms_crlf_bom.srt")
    assert len(es) == 2
    assert es[0].lat == pytest.approx(19 + 7 / 60 + 58 / 3600)
    assert es[0].lon == pytest.approx(72 + 54 / 60 + 53 / 3600)
    assert es[0].wall_time == datetime(2026, 7, 14, 8, 15, 2)


def test_comma_decimal_locale_missing_gps_and_direction_only(fixtures):
    es = parse_srt(fixtures / "srt" / "opencamera_comma_locale_nogps.srt")
    assert len(es) == 4
    assert es[0].lat is None
    assert (es[1].lat, es[1].lon, es[1].alt_m) == (19.11821, 72.90652, 12.0)
    assert (es[2].lat, es[2].lon) == (19.11814, 72.90649)
    assert es[3].lat is None and es[3].compass_deg == 187 and es[3].start_s == 3.0
    assert es[0].wall_time == datetime(2026, 7, 14, 20, 40, 10)
    assert len(entries_to_fixes(es, datetime(2026, 7, 14, tzinfo=UTC))) == 2


def test_generic_dashcam_variants(fixtures):
    es = parse_srt(fixtures / "srt" / "generic_dashcam.srt")
    assert len(es) == 2
    assert (es[0].lat, es[0].lon) == (19.13302, 72.91484)
    assert (es[1].lat, es[1].lon) == (19.13296, 72.9148)
    assert es[0].wall_time == datetime(2026, 7, 14, 8, 15, 2, tzinfo=UTC)
    assert derive_video_start(es, "Asia/Kolkata") == datetime(2026, 7, 14, 8, 15, 2, tzinfo=UTC)


@pytest.mark.parametrize(
    "line,expected",
    [
        ("19.13302, 72.91484", (19.13302, 72.91484)),
        ("-33.8688, 151.2093, 58.0m", (-33.8688, 151.2093)),
        ("19.13302,72.91484", (19.13302, 72.91484)),
        ("-19°7'58\", -72°54'53\"", (-(19 + 7 / 60 + 58 / 3600), -(72 + 54 / 60 + 53 / 3600))),
        ("19°7'58\"N, 72°54'53\"E, 104.9ft", (19 + 7 / 60 + 58 / 3600, 72 + 54 / 60 + 53 / 3600)),
    ],
)
def test_gps_line_variants(line, expected):
    g = parse_gps_line(line)
    assert g is not None
    assert g["lat"] == pytest.approx(expected[0]) and g["lon"] == pytest.approx(expected[1])


def test_feet_altitude_converted():
    g = parse_gps_line("19.1, 72.9, 100.0ft")
    assert g is not None and g["alt_m"] == pytest.approx(30.48)


def test_not_gps():
    assert parse_gps_line("2026-07-14 08:15:02") is None
    assert parse_gps_line("hello") is None


def test_datetime_formats():
    assert parse_datetime("07/14/2026 08:15:02", dayfirst=False) == datetime(2026, 7, 14, 8, 15, 2)
    assert parse_datetime("14/07/2026 08:15:02 PM") == datetime(2026, 7, 14, 20, 15, 2)
    assert parse_datetime("14-Jul-2026 08:15:02") == datetime(2026, 7, 14, 8, 15, 2)
    assert parse_datetime("garbage") is None


def test_text_without_index_lines():
    es = parse_srt_text("00:00:00,000 --> 00:00:00,999\n19.1, 72.9\n\n00:00:01,000 --> 00:00:01,999\n19.2, 72.8\n")
    assert [(e.lat, e.lon) for e in es] == [(19.1, 72.9), (19.2, 72.8)]
