"""Postgres-backed job queue.

* enqueue() inserts a row with status ``queued``.
* claim() atomically picks the oldest ready job with ``SELECT ... FOR UPDATE SKIP LOCKED``
  (so many workers never pick the same row), marks it ``running`` and sets a lease.
  Jobs whose lease expired (worker crashed) are reclaimable.
* complete() / fail(): failures retry with exponential backoff + jitter until
  ``max_attempts``, then the job goes to the ``dead`` (dead-letter) status.
* heartbeat() extends the lease for long jobs.
"""

from __future__ import annotations

import os
import random
import socket
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from pothole.db.models import Job

QUEUED, RUNNING, SUCCEEDED, DEAD = "queued", "running", "succeeded", "dead"


def worker_name() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def now() -> datetime:
    return datetime.now(UTC)


def enqueue(
    session: Session, kind: str, payload: dict[str, Any], *, max_attempts: int = 4, delay_s: float = 0.0
) -> Job:
    job = Job(
        kind=kind,
        payload=payload,
        status=QUEUED,
        max_attempts=max_attempts,
        run_after=now() + timedelta(seconds=delay_s),
    )
    session.add(job)
    session.flush()
    return job


def claim(session: Session, worker: str, lease_s: int, kinds: list[str] | None = None) -> Job | None:
    t = now()
    ready = or_(
        and_(Job.status == QUEUED, Job.run_after <= t),
        and_(Job.status == RUNNING, Job.lease_expires_at < t),  # abandoned by a dead worker
    )
    stmt = select(Job).where(ready)
    if kinds:
        stmt = stmt.where(Job.kind.in_(kinds))
    stmt = stmt.order_by(Job.run_after, Job.id).limit(1).with_for_update(skip_locked=True)
    job = session.execute(stmt).scalar_one_or_none()
    if job is None:
        return None
    if job.status == RUNNING and job.attempts >= job.max_attempts:
        # lease expired on the final attempt: dead-letter it instead of looping forever
        job.status = DEAD
        job.last_error = (job.last_error or "") + "\nlease expired on final attempt"
        session.flush()
        return None
    job.status = RUNNING
    job.attempts += 1
    job.locked_by = worker
    job.lease_expires_at = t + timedelta(seconds=lease_s)
    session.flush()
    return job


def heartbeat(session: Session, job_id: int, worker: str, lease_s: int) -> bool:
    res = session.execute(
        update(Job)
        .where(Job.id == job_id, Job.locked_by == worker, Job.status == RUNNING)
        .values(lease_expires_at=now() + timedelta(seconds=lease_s))
    )
    return bool(res.rowcount)  # type: ignore[attr-defined]


def complete(session: Session, job: Job, result: dict[str, Any] | None = None) -> None:
    job.status = SUCCEEDED
    job.result = result or {}
    job.lease_expires_at = None
    session.flush()


def backoff_seconds(attempt: int, base: float, cap: float, jitter: float = 0.2) -> float:
    delay = min(cap, base * (2 ** max(0, attempt - 1)))
    return delay * (1 + random.uniform(-jitter, jitter))


def fail(session: Session, job: Job, error: str, *, base_s: float = 30.0, cap_s: float = 3600.0) -> None:
    job.last_error = error[-8000:]
    job.lease_expires_at = None
    job.locked_by = None
    if job.attempts >= job.max_attempts:
        job.status = DEAD
    else:
        job.status = QUEUED
        job.run_after = now() + timedelta(seconds=backoff_seconds(job.attempts, base_s, cap_s))
    session.flush()


def requeue_dead(session: Session, job_id: int) -> None:
    job = session.get(Job, job_id)
    if job and job.status == DEAD:
        job.status, job.attempts, job.run_after = QUEUED, 0, now()
        session.flush()
