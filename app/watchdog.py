"""In-memory watchdog for stalled token commits.

The on-call page can arm a watchdog with a request id and a commit
deadline (milliseconds). Once armed, the generation worker reports every
sampled token of the watched request here; the per-token clock starts at
sampling completion (before any SQLite write is attempted). If the oldest
not-yet-committed token stays uncommitted past the deadline, the watchdog
fires exactly once and freezes a *现场 (crime-scene) snapshot*.

Design properties required by the feature spec:

* All state lives behind this object's own lock and is kept off SQLite.
  Reading the snapshot therefore never touches the database lock, so the
  page stays inspectable while a worker is stuck inside an uncommitted
  SQLite write.
* After the snapshot is taken it is immutable: later decode steps and
  commits never overwrite it.
* The snapshot keeps the most recent 16 decode steps, each with the
  watched request's token seq and the actual batch size, plus the largest
  committed seq at fire time and the request (if any) that was inside
  ``save_progress`` at that moment.
* A snapshot can be persisted to a separate SQLite table. If that save
  fails, the in-memory report is untouched and the previous persisted
  report remains readable; the same snapshot can be retried afterwards.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

# Number of decode steps retained for the crime-scene snapshot.
RING_SIZE = 16

# How often the watchdog thread re-checks deadlines.
_POLL_INTERVAL = 0.01

STATUS_DISARMED = "disarmed"
STATUS_WATCHING = "watching"
STATUS_TRIGGERED = "triggered"
STATUS_NOT_TRIGGERED = "not_triggered"


@dataclass
class _Pending:
    seq: int
    sampled_at: float


class Watchdog:
    def __init__(
        self,
        save_report: Callable[[dict], None] | None = None,
        poll_interval: float = _POLL_INTERVAL,
    ):
        # ``save_report`` persists a snapshot dict; it is injected so the
        # watchdog never imports the SQLite layer itself.
        self._save_report = save_report
        self._poll_interval = poll_interval
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._started = False
        self._thread = threading.Thread(
            target=self._run, name="watchdog", daemon=True
        )

        # Arm configuration / live state.
        self._status = STATUS_DISARMED
        self._request_id: str | None = None
        self._deadline_ms: int | None = None
        self._armed_at: float | None = None
        self._pending: deque[_Pending] = deque()
        self._committed_seq = 0
        self._steps: deque[dict] = deque(maxlen=RING_SIZE)
        self._flushing_request: str | None = None
        # Frozen snapshot once fired; never mutated afterwards.
        self._snapshot: dict | None = None
        # Most recently persisted report, reloaded from SQLite on restart.
        self._saved_report: dict | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        self._started = True
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._started:
            self._thread.join(timeout=timeout)

    def load_saved_report(self, report: dict | None) -> None:
        """Seed the last-persisted report at startup (post-restart view)."""
        with self._lock:
            self._saved_report = report

    # ------------------------------------------------------------------
    # Worker-side hooks (called from the generation worker thread)
    # ------------------------------------------------------------------
    def arm(self, request_id: str, deadline_ms: int) -> dict:
        """(Re)arm the watchdog for a request and a fresh deadline."""
        now = time.monotonic()
        with self._cond:
            self._status = STATUS_WATCHING
            self._request_id = request_id
            self._deadline_ms = int(deadline_ms)
            self._armed_at = now
            self._pending.clear()
            self._steps.clear()
            self._flushing_request = None
            self._snapshot = None
            self._cond.notify_all()
        return self.state()

    def record_step(self, request_id: str, seq: int, batch_size: int) -> None:
        """Record one decode step for the watched request.

        Called immediately after sampling finished, so the per-token clock
        starts before any commit is attempted.
        """
        now = time.monotonic()
        with self._lock:
            if self._status != STATUS_WATCHING or request_id != self._request_id:
                return
            self._pending.append(_Pending(seq=seq, sampled_at=now))
            self._steps.append({
                "seq": int(seq),
                "batch_size": int(batch_size),
            })

    def on_commit(self, request_id: str, committed_seq: int) -> None:
        """Mark every sampled token up to ``committed_seq`` as durable."""
        with self._lock:
            if request_id != self._request_id:
                return
            self._committed_seq = max(self._committed_seq, int(committed_seq))
            while self._pending and self._pending[0].seq <= self._committed_seq:
                self._pending.popleft()

    def on_job_end(self, request_id: str) -> None:
        """Watched request finished (or failed) without ever timing out."""
        with self._cond:
            if (self._status == STATUS_WATCHING
                    and request_id == self._request_id):
                self._status = STATUS_NOT_TRIGGERED
                self._pending.clear()
                self._cond.notify_all()

    def mark_not_triggered(self) -> None:
        """Force the not-triggered outcome (e.g. arming a finished request)."""
        with self._cond:
            if self._status == STATUS_WATCHING:
                self._status = STATUS_NOT_TRIGGERED
                self._pending.clear()
                self._cond.notify_all()

    def flush_in_progress(self, request_id: str):
        """Context manager marking a request inside a progress save."""
        watchdog = self

        class _FlushGuard:
            def __enter__(self):
                with watchdog._lock:
                    watchdog._flushing_request = request_id
                return self

            def __exit__(self, exc_type, exc, tb):
                with watchdog._lock:
                    if watchdog._flushing_request == request_id:
                        watchdog._flushing_request = None
                return False

        return _FlushGuard()

    # ------------------------------------------------------------------
    # Timeout detection (dedicated thread, no SQLite access)
    # ------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait(timeout=self._poll_interval)
                if self._stop.is_set():
                    return
                if self._status != STATUS_WATCHING or not self._pending:
                    continue
                oldest = self._pending[0]
                deadline_s = (self._deadline_ms or 0) / 1000.0
                # Fire only once the token has been uncommitted for a full
                # deadline span measured from its sampling instant. A token
                # sampled and committed between two poll ticks never reaches
                # this branch (on_commit removed it), so fast normal flushes
                # do not produce false triggers even with tiny deadlines.
                if time.monotonic() - oldest.sampled_at >= deadline_s:
                    self._fire_locked(oldest)

    def _fire_locked(self, oldest: _Pending) -> None:
        # Freeze an immutable snapshot of the current scene.
        self._snapshot = {
            "request_id": self._request_id,
            "deadline_ms": self._deadline_ms,
            "triggered_at": time.time(),
            "oldest_uncommitted_seq": oldest.seq,
            "oldest_wait_ms": round(
                (time.monotonic() - oldest.sampled_at) * 1000.0, 3
            ),
            "max_committed_seq": self._committed_seq,
            "flushing_request": self._flushing_request,
            "recent_steps": list(self._steps),
        }
        self._status = STATUS_TRIGGERED

    # ------------------------------------------------------------------
    # Read side (API thread); never touches SQLite
    # ------------------------------------------------------------------
    def state(self) -> dict:
        with self._lock:
            now = time.monotonic()
            pending = [
                {
                    "seq": p.seq,
                    "waiting_ms": round((now - p.sampled_at) * 1000.0, 3),
                }
                for p in self._pending
            ]
            return {
                "status": self._status,
                "request_id": self._request_id,
                "deadline_ms": self._deadline_ms,
                "armed_at": self._armed_at,
                "max_committed_seq": self._committed_seq,
                "flushing_request": self._flushing_request,
                "pending_tokens": pending,
                "recent_steps": list(self._steps),
                "snapshot": self._snapshot,
                "saved_report": self._saved_report,
            }

    # ------------------------------------------------------------------
    # Persistence of a fired snapshot
    # ------------------------------------------------------------------
    def save_snapshot(self) -> dict:
        """Persist the frozen snapshot via the injected writer.

        On failure the in-memory snapshot is retained and the previous
        persisted report stays available; the caller may retry.
        """
        if self._save_report is None:  # pragma: no cover - defensive
            raise RuntimeError("no persistence writer configured")
        with self._lock:
            if self._status != STATUS_TRIGGERED or self._snapshot is None:
                raise RuntimeError("no triggered snapshot to save")
            report = dict(self._snapshot)
        # The write happens outside the watchdog lock so a blocked SQLite
        # write never blocks snapshot reads.
        self._save_report(report)
        with self._lock:
            self._saved_report = report
        return report
