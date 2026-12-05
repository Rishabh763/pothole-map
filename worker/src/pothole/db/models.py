"""SQLAlchemy 2 ORM models (PostgreSQL 16 + PostGIS). Geometries are EPSG:4326 lon/lat."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from geoalchemy2 import Geometry
from sqlalchemy import (
    ARRAY,
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Drive(Base):
    __tablename__ = "drives"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    device_id: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), default="uploaded")  # uploaded|processing|done|failed
    video_key: Mapped[str | None] = mapped_column(Text)
    gps_key: Mapped[str | None] = mapped_column(Text)
    gps_format: Mapped[str | None] = mapped_column(String(8))  # srt|gpx
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    length_m: Mapped[float | None] = mapped_column(Float)
    stats: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    raw_deleted: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Coverage(Base):
    __tablename__ = "coverage"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    drive_id: Mapped[int] = mapped_column(ForeignKey("drives.id", ondelete="CASCADE"), index=True)
    geom = mapped_column(Geometry("LINESTRING", srid=4326, spatial_index=False), nullable=False)
    headings: Mapped[list[float]] = mapped_column(ARRAY(Float))
    times: Mapped[list[float]] = mapped_column(ARRAY(Float))
    length_m: Mapped[float] = mapped_column(Float)

    __table_args__ = (Index("ix_coverage_geom", "geom", postgresql_using="gist"),)


class Pothole(Base):
    """A deduplicated physical defect, fused from one or more observations."""

    __tablename__ = "potholes"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    geom = mapped_column(Geometry("POINT", srid=4326, spatial_index=False), nullable=False)
    cls: Mapped[str] = mapped_column(String(8))
    class_votes: Mapped[dict[str, float]] = mapped_column(JSONB, default=dict)
    severity: Mapped[str] = mapped_column(String(8), default="low")   # low|medium|high
    severity_score: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(24), default="open")  # open|likely_repaired|repaired|false_positive
    max_conf: Mapped[float] = mapped_column(Float, default=0.0)
    width_m: Mapped[float | None] = mapped_column(Float)
    area_m2: Mapped[float | None] = mapped_column(Float)
    heading_deg: Mapped[float | None] = mapped_column(Float)
    pos_weight: Mapped[float] = mapped_column(Float, default=0.0)    # sum of 1/sigma^2 used in the mean
    sigma_m: Mapped[float | None] = mapped_column(Float)
    n_observations: Mapped[int] = mapped_column(Integer, default=0)
    n_drives: Mapped[int] = mapped_column(Integer, default=0)
    miss_count: Mapped[int] = mapped_column(Integer, default=0)
    phash: Mapped[str | None] = mapped_column(String(32))
    hist: Mapped[list[float] | None] = mapped_column(ARRAY(Float))
    best_crop_key: Mapped[str | None] = mapped_column(Text)
    best_context_key: Mapped[str | None] = mapped_column(Text)
    edge_id: Mapped[str | None] = mapped_column(String(64))
    road_name: Mapped[str | None] = mapped_column(Text)
    ward: Mapped[str | None] = mapped_column(String(64), index=True)
    first_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_checked: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    repaired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    observations: Mapped[list[Observation]] = relationship(back_populates="pothole")

    __table_args__ = (Index("ix_potholes_geom", "geom", postgresql_using="gist"),)


class Observation(Base):
    """One ByteTrack track in one drive, geolocated from its nearest frame."""

    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    drive_id: Mapped[int] = mapped_column(ForeignKey("drives.id", ondelete="CASCADE"), index=True)
    pothole_id: Mapped[int | None] = mapped_column(ForeignKey("potholes.id", ondelete="SET NULL"), index=True)
    track_id: Mapped[int] = mapped_column(Integer)
    cls: Mapped[str] = mapped_column(String(8))
    max_conf: Mapped[float] = mapped_column(Float)
    n_frames: Mapped[int] = mapped_column(Integer)
    t_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    t_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    geom = mapped_column(Geometry("POINT", srid=4326, spatial_index=False), nullable=False)
    cam_geom = mapped_column(Geometry("POINT", srid=4326, spatial_index=False))
    heading_deg: Mapped[float] = mapped_column(Float)
    distance_m: Mapped[float] = mapped_column(Float)
    sigma_m: Mapped[float] = mapped_column(Float)
    width_m: Mapped[float | None] = mapped_column(Float)
    area_m2: Mapped[float | None] = mapped_column(Float)
    bbox: Mapped[list[float]] = mapped_column(ARRAY(Float))
    phash: Mapped[str | None] = mapped_column(String(32))
    hist: Mapped[list[float] | None] = mapped_column(ARRAY(Float))
    crop_key: Mapped[str | None] = mapped_column(Text)
    context_key: Mapped[str | None] = mapped_column(Text)
    edge_id: Mapped[str | None] = mapped_column(String(64))
    road_name: Mapped[str | None] = mapped_column(Text)
    match_score: Mapped[float | None] = mapped_column(Float)

    pothole: Mapped[Pothole | None] = relationship(back_populates="observations")

    __table_args__ = (Index("ix_observations_geom", "geom", postgresql_using="gist"),)


class PotholeEvent(Base):
    __tablename__ = "pothole_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    pothole_id: Mapped[int] = mapped_column(ForeignKey("potholes.id", ondelete="CASCADE"), index=True)
    drive_id: Mapped[int | None] = mapped_column(ForeignKey("drives.id", ondelete="SET NULL"))
    kind: Mapped[str] = mapped_column(String(24))  # created|observed|missed|likely_repaired|reopened|status_set
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Ward(Base):
    __tablename__ = "wards"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    geom = mapped_column(Geometry("MULTIPOLYGON", srid=4326, spatial_index=False), nullable=False)

    __table_args__ = (Index("ix_wards_geom", "geom", postgresql_using="gist"),)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    ward: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="pending")  # pending|done|failed
    pdf_key: Mapped[str | None] = mapped_column(Text)
    csv_key: Mapped[str | None] = mapped_column(Text)
    n_potholes: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Job(Base):
    """Postgres-backed job queue row (see pothole.queue)."""

    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|succeeded|dead
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=4)
    run_after: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_by: Mapped[str | None] = mapped_column(String(128))
    last_error: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (Index("ix_jobs_ready", "status", "run_after"),)
