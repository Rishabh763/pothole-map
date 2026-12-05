"""Parse GPS-bearing video subtitle (.srt) files, primarily from Open Camera.

Open Camera (Settings > Video > "Video subtitles") writes one entry per second. Its source
(MyApplicationInterface / TextFormatter) builds each entry as::

    12
    00:00:11,000 --> 00:00:11,999
    2026-07-14 08:15:13                 <- date + time stamp (formats are user preferences)
    19.13302, 72.91484, 32.5m, 214°     <- lat, lon[, altitude][, compass direction]

Variants handled here:
  * date formats yyyy-MM-dd, dd/MM/yyyy, MM/dd/yyyy, locale long forms; 24 h or 12 h times
  * decimal degrees (Android ``Location.convert``, up to 5 decimals, locale may use ``,``)
    or DMS (``19°7'58", 72°54'53"``, negative sign prefix, no hemisphere letter)
  * altitude in m or ft, optional; compass direction optional or on its own
  * BOM, CRLF, missing index lines, ``.`` instead of ``,`` in timestamps
  * generic dashcam-style ``Lat: .. Lon: ..`` / ``GPS (lat, lon)`` lines
Entries without a position are kept (time only) so callers can see gaps.
The compass value is device orientation, not direction of travel; ``sync`` derives heading
from successive fixes instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from pothole.ingest.types import GpsFix

_TS = r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
_TIMING_RE = re.compile(rf"^\s*{_TS}\s*-->\s*{_TS}")
_DMS_RE = re.compile(r"(-?)(\d{1,3})\s*°\s*(\d{1,2})\s*'\s*(\d{1,2}(?:[.,]\d+)?)\s*(?:\"|'')?\s*([NSEW])?", re.I)
_LATLON_LABEL_RE = re.compile(
    r"lat(?:itude)?\s*[:=]?\s*(-?\d{1,3}[.,]\d+).*?lon(?:g(?:itude)?)?\s*[:=]?\s*(-?\d{1,3}[.,]\d+)", re.I
)
_DECIMAL = r"-?\d{1,3}(?:[.,]\d+)?"
_ALT_RE = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*(m|ft|metres|meters|feet)$", re.I)
_DIR_RE = re.compile(r"^(\d{1,3})\s*°$")

DATETIME_FORMATS_DMY = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %I:%M:%S %p", "%Y/%m/%d %H:%M:%S",
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p",
    "%d-%b-%Y %H:%M:%S", "%d-%b-%Y %I:%M:%S %p", "%b %d, %Y %H:%M:%S", "%b %d, %Y %I:%M:%S %p",
    "%d %b %Y %H:%M:%S", "%d %b %Y %I:%M:%S %p", "%Y-%m-%dT%H:%M:%S",
]


@dataclass(slots=True)
class SrtEntry:
    start_s: float
    end_s: float
    wall_time: datetime | None      # as written (naive local time unless the file had a zone)
    lat: float | None
    lon: float | None
    alt_m: float | None = None
    compass_deg: float | None = None
    raw: str = ""


def _ts_to_s(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def _num(tok: str) -> float:
    return float(tok.replace(",", "."))


def _dms_to_deg(sign: str, d: str, m: str, s: str, hemi: str | None) -> float:
    val = int(d) + int(m) / 60.0 + _num(s) / 3600.0
    neg = sign == "-" or (hemi is not None and hemi.upper() in ("S", "W"))
    return -val if neg else val


def parse_datetime(text: str, dayfirst: bool = True) -> datetime | None:
    t = re.sub(r"\s+", " ", text.strip()).replace("a.m.", "AM").replace("p.m.", "PM")
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(t)
    except ValueError:
        pass
    fmts = DATETIME_FORMATS_DMY
    if not dayfirst:  # try US month-first before day-first
        fmts = [f for f in fmts if f.startswith("%m")] + [f for f in fmts if not f.startswith("%m")]
    for fmt in fmts:
        try:
            return datetime.strptime(t, fmt)
        except ValueError:
            continue
    return None


def _split_fields(line: str) -> list[str]:
    # Open Camera joins fields with ", ". Decimal commas (some locales) have no space after them.
    if re.search(r",\s", line):
        return [f.strip() for f in re.split(r",\s+", line) if f.strip()]
    if re.fullmatch(rf"\s*{_DECIMAL}\s*,\s*{_DECIMAL}\s*", line.replace(" ", "")):
        return [f.strip() for f in line.split(",")]
    return [line.strip()]


def parse_gps_line(line: str) -> dict[str, float] | None:
    """Return {'lat','lon'[, 'alt_m'][, 'compass_deg']} or {'compass_deg'} or None."""
    out: dict[str, float] = {}
    m = _LATLON_LABEL_RE.search(line)
    if m:
        out["lat"], out["lon"] = _num(m.group(1)), _num(m.group(2))
        return out
    dms = list(_DMS_RE.finditer(line))
    if len(dms) >= 2:
        out["lat"] = _dms_to_deg(*dms[0].groups())
        out["lon"] = _dms_to_deg(*dms[1].groups())
        rest = line[dms[1].end():]
        for f in _split_fields(rest.strip(" ,")):
            _parse_tail(f, out)
        return out
    inner = re.search(r"\(([^)]*)\)", line)
    fields = _split_fields(inner.group(1) if inner and "gps" in line.lower() else line)
    if len(fields) >= 2 and all(re.fullmatch(_DECIMAL, f) for f in fields[:2]):
        lat, lon = _num(fields[0]), _num(fields[1])
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            out["lat"], out["lon"] = lat, lon
            for f in fields[2:]:
                _parse_tail(f, out)
            return out
    if len(fields) == 1 and _DIR_RE.match(fields[0]):
        _parse_tail(fields[0], out)
        return out
    return None


def _parse_tail(field: str, out: dict[str, float]) -> None:
    if m := _ALT_RE.match(field):
        v = _num(m.group(1))
        out["alt_m"] = v * 0.3048 if m.group(2).lower().startswith("f") else v
    elif m := _DIR_RE.match(field):
        out["compass_deg"] = float(m.group(1)) % 360.0


def parse_srt_text(text: str, dayfirst: bool = True) -> list[SrtEntry]:
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    entries: list[SrtEntry] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = _TIMING_RE.match(lines[i])
        if not m:
            i += 1
            continue
        start, end = _ts_to_s(*m.groups()[:4]), _ts_to_s(*m.groups()[4:])
        i += 1
        body: list[str] = []
        while i < len(lines) and lines[i].strip() != "" and not _TIMING_RE.match(lines[i]):
            body.append(lines[i].strip())
            i += 1
        # a bare integer just before the next timing line is that entry's index
        if body and body[-1].isdigit() and i < len(lines) and _TIMING_RE.match(lines[i]):
            body.pop()
        entries.append(_parse_body(start, end, body, dayfirst))
    return entries


def _parse_body(start: float, end: float, body: list[str], dayfirst: bool) -> SrtEntry:
    entry = SrtEntry(start, end, None, None, None, raw="\n".join(body))
    text_lines: list[str] = []
    for line in body:
        gps = parse_gps_line(line)
        if gps and "lat" in gps:
            entry.lat, entry.lon = gps["lat"], gps["lon"]
            entry.alt_m = gps.get("alt_m")
            entry.compass_deg = gps.get("compass_deg", entry.compass_deg)
        elif gps and "compass_deg" in gps:
            entry.compass_deg = gps["compass_deg"]
        else:
            text_lines.append(line)
    if text_lines:
        entry.wall_time = parse_datetime(" ".join(text_lines), dayfirst) or next(
            (dt for ln in text_lines if (dt := parse_datetime(ln, dayfirst))), None
        )
    return entry


def parse_srt(path: str | Path, dayfirst: bool = True) -> list[SrtEntry]:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return parse_srt_text(raw.decode(enc), dayfirst)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def derive_video_start(entries: list[SrtEntry], tz: str) -> datetime | None:
    """Video start (UTC) = median over entries of (wall_time - start offset)."""
    zone = ZoneInfo(tz)
    starts = []
    for e in entries:
        if e.wall_time is None:
            continue
        wt = e.wall_time if e.wall_time.tzinfo else e.wall_time.replace(tzinfo=zone)
        starts.append(wt - timedelta(seconds=e.start_s))
    if not starts:
        return None
    starts.sort()
    return starts[len(starts) // 2].astimezone(ZoneInfo("UTC"))


def entries_to_fixes(entries: list[SrtEntry], video_start_utc: datetime) -> list[GpsFix]:
    """Fixes timed by their position in the video (robust to the 1 s stamp resolution)."""
    fixes = [
        GpsFix(
            time=video_start_utc + timedelta(seconds=e.start_s),
            lat=e.lat,
            lon=e.lon,
            alt_m=e.alt_m,
            compass_deg=e.compass_deg,
            video_offset_s=e.start_s,
        )
        for e in entries
        if e.lat is not None and e.lon is not None and not (e.lat == 0.0 and e.lon == 0.0)
    ]
    fixes.sort(key=lambda f: f.time)
    return fixes
