import threading
from datetime import timedelta

from pothole import queue
from pothole.db.models import Job


def test_claim_complete(db):
    with db() as s:
        queue.enqueue(s, "process_drive", {"drive_id": 1})
        s.commit()
    with db() as s:
        j = queue.claim(s, "w1", 60)
        assert j is not None and j.status == "running" and j.attempts == 1 and j.locked_by == "w1"
        queue.complete(s, j, {"ok": True})
        s.commit()
    with db() as s:
        assert queue.claim(s, "w1", 60) is None
        assert s.query(Job).one().status == "succeeded"


def test_skip_locked_no_double_claim(db):
    with db() as s:
        for i in range(20):
            queue.enqueue(s, "k", {"i": i})
        s.commit()
    claimed: list[int] = []
    lock = threading.Lock()

    def work(name):
        while True:
            with db() as s:
                j = queue.claim(s, name, 60)
                if j is None:
                    s.commit()
                    return
                with lock:
                    claimed.append(j.id)
                queue.complete(s, j)
                s.commit()

    ts = [threading.Thread(target=work, args=(f"w{i}",)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(claimed) == sorted(set(claimed)) and len(claimed) == 20


def test_retry_backoff_then_dead_letter(db):
    with db() as s:
        queue.enqueue(s, "k", {}, max_attempts=2)
        s.commit()
    with db() as s:
        j = queue.claim(s, "w", 60)
        queue.fail(s, j, "boom", base_s=30, cap_s=60)
        s.commit()
        assert j.status == "queued" and j.run_after > queue.now() + timedelta(seconds=20)
        assert queue.claim(s, "w", 60) is None          # still backing off
        j.run_after = queue.now() - timedelta(seconds=1)
        s.commit()
        j2 = queue.claim(s, "w", 60)
        assert j2.id == j.id and j2.attempts == 2
        queue.fail(s, j2, "boom again")
        s.commit()
        assert j2.status == "dead" and "boom again" in j2.last_error
        queue.requeue_dead(s, j2.id)
        assert j2.status == "queued" and j2.attempts == 0


def test_expired_lease_is_reclaimed(db):
    with db() as s:
        queue.enqueue(s, "k", {})
        s.commit()
        j = queue.claim(s, "crashed", 60)
        j.lease_expires_at = queue.now() - timedelta(seconds=1)
        s.commit()
        j2 = queue.claim(s, "w2", 60)
        assert j2.id == j.id and j2.locked_by == "w2" and j2.attempts == 2
        assert queue.heartbeat(s, j2.id, "w2", 120)
        assert not queue.heartbeat(s, j2.id, "crashed", 120)
