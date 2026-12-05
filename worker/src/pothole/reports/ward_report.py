"""Ward-wise PDF (ReportLab) + CSV reports, ready to attach to BMC complaints.

Each pothole gets: blurred photo + context frame, coordinates, a map link, the road name,
class, severity, estimated size, first/last seen and how many independent drives saw it,
plus a short complaint text that can be pasted into the complaint channel.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import UTC, datetime

from geoalchemy2.shape import to_shape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import select
from sqlalchemy.orm import Session

from pothole.config import Settings
from pothole.db.models import Pothole
from pothole.storage import Storage

CLASS_NAMES = {
    "D40": "Pothole", "D20": "Alligator cracking", "D10": "Transverse crack", "D00": "Longitudinal crack",
}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
UNASSIGNED = "Unassigned"


@dataclass(slots=True)
class ReportItem:
    id: int
    lat: float
    lon: float
    cls: str
    severity: str
    severity_score: float
    road_name: str | None
    width_m: float | None
    area_m2: float | None
    first_seen: datetime | None
    last_seen: datetime | None
    n_drives: int
    status: str
    crop_key: str | None
    context_key: str | None

    @property
    def map_url(self) -> str:
        return f"https://www.google.com/maps?q={self.lat:.6f},{self.lon:.6f}"

    def complaint_text(self) -> str:
        size = f", approx. {self.width_m:.1f} m wide" if self.width_m else ""
        road = f" on {self.road_name}" if self.road_name else ""
        seen = self.last_seen.strftime("%d %b %Y") if self.last_seen else "recently"
        return (
            f"{CLASS_NAMES.get(self.cls, self.cls)}{road}{size} at {self.lat:.6f}, {self.lon:.6f} "
            f"({self.map_url}). Severity: {self.severity}. Last seen {seen}; "
            f"confirmed on {self.n_drives} separate drive(s). Ref: pothole-map #{self.id}."
        )


def query_items(session: Session, ward: str, limit: int, statuses: tuple[str, ...] = ("open",)) -> list[ReportItem]:
    stmt = select(Pothole).where(Pothole.status.in_(statuses))
    stmt = stmt.where(Pothole.ward.is_(None)) if ward == UNASSIGNED else stmt.where(Pothole.ward == ward)
    items = []
    for p in session.scalars(stmt).all():
        g = to_shape(p.geom)
        items.append(
            ReportItem(
                p.id, g.y, g.x, p.cls, p.severity, p.severity_score, p.road_name, p.width_m, p.area_m2,
                p.first_seen, p.last_seen, p.n_drives, p.status, p.best_crop_key, p.best_context_key,
            )
        )
    items.sort(key=lambda i: (SEVERITY_ORDER.get(i.severity, 3), -i.severity_score, i.id))
    return items[:limit]


def build_csv(items: list[ReportItem]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "lat", "lon", "class", "severity", "score", "road", "width_m", "area_m2",
                "first_seen", "last_seen", "n_drives", "map_url", "complaint_text"])
    for i in items:
        w.writerow([
            i.id, f"{i.lat:.6f}", f"{i.lon:.6f}", i.cls, i.severity, i.severity_score, i.road_name or "",
            f"{i.width_m:.2f}" if i.width_m else "", f"{i.area_m2:.2f}" if i.area_m2 else "",
            i.first_seen.isoformat() if i.first_seen else "", i.last_seen.isoformat() if i.last_seen else "",
            i.n_drives, i.map_url, i.complaint_text(),
        ])
    return buf.getvalue().encode("utf-8")


def _img(storage: Storage, key: str | None, max_w: float, max_h: float) -> Image | Paragraph:
    if not key:
        return Paragraph("(no photo)", getSampleStyleSheet()["Normal"])
    try:
        data = storage.get_bytes(key)
    except Exception:
        return Paragraph("(photo unavailable)", getSampleStyleSheet()["Normal"])
    img = Image(io.BytesIO(data))
    scale = min(max_w / img.imageWidth, max_h / img.imageHeight)
    img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
    return img


def build_pdf(items: list[ReportItem], ward: str, settings: Settings, storage: Storage) -> bytes:
    rc = settings.reports
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
        title=f"{rc.title} - {ward}", author=rc.organisation,
    )
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8, leading=10)
    story: list = [
        Paragraph(f"{rc.title}: ward {ward}", ss["Title"]),
        Paragraph(
            f"Generated {datetime.now(UTC).strftime('%d %b %Y %H:%M UTC')} by {rc.organisation}. "
            f"{len(items)} open defect(s), most severe first. Faces and number plates are blurred.",
            ss["Normal"],
        ),
        Spacer(1, 4 * mm),
    ]
    counts = {k: sum(1 for i in items if i.severity == k) for k in ("high", "medium", "low")}
    t = Table([["High", "Medium", "Low", "Total"], [counts["high"], counts["medium"], counts["low"], len(items)]])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee"))]))
    story += [t, Spacer(1, 4 * mm)]
    if rc.complaint_channels:
        story.append(Paragraph("Where to file", ss["Heading3"]))
        for ch in rc.complaint_channels:
            story.append(Paragraph(f"<b>{ch.name}</b>: {ch.detail}", small))
        story.append(Spacer(1, 4 * mm))
    for i in items:
        size = f"Estimated width: {i.width_m:.1f} m" if i.width_m else "Estimated width: n/a"
        if i.area_m2:
            size += f", area {i.area_m2:.2f} m2"
        seen = (
            f"First seen {i.first_seen:%d %b %Y}, last seen {i.last_seen:%d %b %Y}; "
            if i.first_seen and i.last_seen else ""
        )
        details = Paragraph(
            f"<b>#{i.id} {CLASS_NAMES.get(i.cls, i.cls)}</b> - severity <b>{i.severity}</b> ({i.severity_score:.2f})<br/>"
            f"Location: {i.lat:.6f}, {i.lon:.6f} - <link href='{i.map_url}' color='blue'>open map</link><br/>"
            f"Road: {i.road_name or 'unknown'}<br/>{size}<br/>{seen}{i.n_drives} drive(s)",
            small,
        )
        complaint = Paragraph(f"<i>Complaint text:</i> {i.complaint_text()}", small)
        row = Table(
            [[_img(storage, i.crop_key, 45 * mm, 40 * mm), _img(storage, i.context_key, 70 * mm, 40 * mm), details],
             ["", "", complaint]],
            colWidths=[48 * mm, 73 * mm, 60 * mm],
        )
        row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("SPAN", (0, 1), (1, 1)),
                                 ("BOX", (0, 0), (-1, -1), 0.5, colors.grey)]))
        story += [KeepTogether([row]), Spacer(1, 3 * mm)]
    doc.build(story)
    return buf.getvalue()


def generate_ward_report(session: Session, storage: Storage, settings: Settings, ward: str) -> dict[str, object]:
    from pothole.db.models import Report

    items = query_items(session, ward, settings.reports.max_potholes_per_report)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in ward)
    pdf_key, csv_key = f"reports/{safe}/{stamp}.pdf", f"reports/{safe}/{stamp}.csv"
    storage.put_bytes(pdf_key, build_pdf(items, ward, settings, storage), "application/pdf")
    storage.put_bytes(csv_key, build_csv(items), "text/csv")
    rep = Report(ward=ward, status="done", pdf_key=pdf_key, csv_key=csv_key, n_potholes=len(items))
    session.add(rep)
    session.flush()
    return {"report_id": rep.id, "pdf_key": pdf_key, "csv_key": csv_key, "n_potholes": len(items)}
