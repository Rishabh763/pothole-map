"""Worker process: claims jobs from the Postgres queue and runs their handlers.

Job kinds:
  process_drive  {"drive_id": int}
  ward_report    {"ward": str}
A background thread extends the lease while a job runs; SIGTERM finishes the current job
and exits.
"""

from __future__ import annotations

import signal
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from pothole import queue
from pothole.config import Settings
from pothole.db.models import Drive
from pothole.logging import get_logger
from pothole.storage import Storage

log = get_logger(__name__)
Handler = Callable[[dict[str, Any]], dict[str, Any]]


class Worker:
    def __init__(
        self, settings: Settings, factory: sessionmaker[Session], storage: Storage,
        handlers: dict[str, Handler] | None = None, name: str | None = None,
    ) -> None:
        self.settings, self.factory, self.storage = settings, factory, storage
        self.name = name or queue.worker_name()
        self.handlers: dict[str, Handler] = handlers or {}
        self._stop = threading.Event()
        self._components: Any = None

    # ------------------------------------------------------------------ handlers
    def default_handlers(self) -> dict[str, Handler]:
        return {"process_drive": self._process_drive, "ward_report": self._ward_report}

    def _get_components(self):  # type: ignore[no-untyped-def]
        if self._components is None:
            from pothole.detect.factory import build_detector
            from pothole.geo.snap import RoadSnapper
            from pothole.pipeline import Components
            from pothole.privacy.blur import build_anonymizer

            snapper = None
            sc = self.settings.geo.snap
            if sc.enabled:
                path = self.settings.resolve_path(sc.graph_path)
                assert path is not None
                try:
                    snapper = RoadSnapper.from_settings(sc, path)
                except Exception as e:
                    log.warning("road_snapping_disabled", error=str(e))
            self._components = Components(build_detector(self.settings), build_anonymizer(self.settings), snapper)
        return self._components

    def _process_drive(self, payload: dict[str, Any]) -> dict[str, Any]:
        from pothole.pipeline import process_drive

        return process_drive(self.settings, self.factory, self.storage, int(payload["drive_id"]), self._get_components())

    def _ward_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        from pothole.reports.ward_report import generate_ward_report

        with self.factory() as s:
            res = generate_ward_report(s, self.storage, self.settings, str(payload["ward"]))
            s.commit()
        return res

    # ------------------------------------------------------------------ loop
    def stop(self, *_: Any) -> None:
        self._stop.set()

    def _heartbeat(self, job_id: int, done: threading.Event) -> None:
        lease = self.settings.queue.lease_seconds
        while not done.wait(max(5.0, lease / 3)):
            try:
                with self.factory() as s:
                    queue.heartbeat(s, job_id, self.name, lease)
                    s.commit()
            except Exception as e:
                log.warning("heartbeat_failed", job_id=job_id, error=str(e))

    def run_once(self) -> bool:
        """Claim and run at most one job. Returns True if a job was processed."""
        handlers = self.handlers or self.default_handlers()
        qc = self.settings.queue
        with self.factory() as s:
            job = queue.claim(s, self.name, qc.lease_seconds, list(handlers))
            s.commit()
            if job is None:
                return False
            job_id, kind, payload, attempt = job.id, job.kind, dict(job.payload), job.attempts
        log.info("job_started", job_id=job_id, kind=kind, attempt=attempt)
        done = threading.Event()
        hb = threading.Thread(target=self._heartbeat, args=(job_id, done), daemon=True)
        hb.start()
        try:
            result = handlers[kind](payload)
        except Exception as e:
            err = "".join(traceback.format_exception(e))
            with self.factory() as s:
                j = s.get(queue.Job, job_id)
                assert j is not None
                queue.fail(s, j, err, base_s=qc.backoff_base_s, cap_s=qc.backoff_max_s)
                if j.status == queue.DEAD and kind == "process_drive":
                    d = s.get(Drive, int(payload.get("drive_id", 0)))
                    if d is not None:
                        d.status = "failed"
                s.commit()
                log.error("job_failed", job_id=job_id, kind=kind, attempt=attempt, status=j.status, error=str(e))
        else:
            with self.factory() as s:
                j = s.get(queue.Job, job_id)
                assert j is not None
                queue.complete(s, j, result)
                s.commit()
            log.info("job_succeeded", job_id=job_id, kind=kind)
        finally:
            done.set()
        return True

    def run_forever(self) -> None:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        log.info("worker_started", worker=self.name)
        while not self._stop.is_set():
            try:
                worked = self.run_once()
            except Exception as e:
                log.error("worker_loop_error", error=str(e))
                worked = False
            if not worked:
                self._stop.wait(self.settings.queue.poll_interval_s)
        log.info("worker_stopped", worker=self.name)


def wait_for_db(factory: sessionmaker[Session], timeout_s: float = 60.0) -> None:
    from sqlalchemy import text

    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with factory() as s:
                s.execute(text("SELECT 1"))
            return
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(1.0)
