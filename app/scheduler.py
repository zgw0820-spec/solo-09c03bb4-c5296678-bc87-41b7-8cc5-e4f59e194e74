"""Background generation engine.

One worker thread owns all NumPy generation work. Each tick it:

1. picks up newly submitted (queued) requests and joins them into the
   active batch -- a request can therefore be inserted into a running
   batch at any time;
2. advances every active request by exactly one token on a shared
   batched forward pass (see :mod:`app.model` for why solo and mixed
   runs stay bit-identical);
3. persists progress to SQLite at least once every four new tokens,
   plus a final flush when the request finishes or the service stops.

On startup, requests left in ``running`` state are rebuilt from the
stored RNG/RNN state and continued from the next sequence number; saved
tokens are never recomputed.
"""

from __future__ import annotations

import logging
import pickle
import threading

import numpy as np

from .db import (
    FLUSH_EVERY,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    Store,
)
from .model import (
    RNNState,
    forward,
    load_weights,
    step_batch,
)
from .watchdog import Watchdog

log = logging.getLogger("scheduler")


class _Job:
    """In-memory bookkeeping for one active request."""

    def __init__(self, request_id: str, seed: int, length: int,
                 prompt_token_ids: list[int]):
        self.request_id = request_id
        self.length = length
        self.prompt_token_ids = list(prompt_token_ids)
        self.rng = np.random.default_rng(seed)
        self.state = RNNState.initial(1)
        self.next_seq = 1
        self.since_flush = 0
        self.pending: list[int] = []
        self.done = False
        self.prompt_primed = False


class Scheduler:
    def __init__(self, store: Store, weights_path: str,
                 tick_interval: float = 0.05):
        self.store = store
        self.weights = load_weights(weights_path)
        self.tick_interval = tick_interval
        self._jobs: dict[str, _Job] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        # The watchdog keeps its state off SQLite so the stall scene stays
        # readable even while a worker write is blocked.
        self.watchdog = Watchdog(
            save_report=store.save_watchdog_report
        )
        self._thread = threading.Thread(
            target=self._run, name="generation-worker", daemon=True
        )

    def start(self) -> None:
        self._recover()
        self.watchdog.load_saved_report(self.store.latest_watchdog_report())
        self.watchdog.start()
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=timeout)
        # Final safety flush even if the worker was killed mid-tick.
        for job in self._jobs.values():
            if not job.done and job.pending:
                self._flush(job, STATUS_RUNNING)
        self.watchdog.stop()

    # ------------------------------------------------------------------
    def notify_new_request(self) -> None:
        self._wake.set()

    def _recover(self) -> None:
        """Rebuild running jobs from SQLite after a restart."""
        for rec in self.store.list_requests():
            if rec.status != STATUS_RUNNING:
                continue
            saved = self.store.load_gen_state(rec.request_id)
            if saved is None:
                # Marked running but never got a state: restart as queued.
                self.store.mark_status(rec.request_id, STATUS_QUEUED)
                continue
            job = _Job(rec.request_id, rec.seed, rec.length,
                       rec.prompt_token_ids)
            job.rng.bit_generator.state = self._restore_rng_state(
                saved["rng_state"]
            )
            job.state.hidden = saved["hidden"].copy()
            job.state.prev = np.array([saved["prev_id"]], dtype=np.int64)
            job.next_seq = saved["next_seq"]
            job.prompt_primed = True
            # A hard crash can leave a fully-produced request still flagged
            # running (the final flush committed tokens but not the status).
            if job.next_seq > job.length:
                job.done = True
                self.store.mark_status(rec.request_id, STATUS_DONE)
                continue
            self._jobs[rec.request_id] = job
            log.info("recovered %s at seq %d/%d", rec.request_id,
                     job.next_seq - 1, job.length)

    @staticmethod
    def _restore_rng_state(blob: np.ndarray) -> dict:
        # The blob was produced from bit_generator.state pickle; default_rng
        # state is a nested tuple structure, so we persist the full pickle.
        return pickle.loads(blob.tobytes())

    # ------------------------------------------------------------------
    def _pickup_queued(self) -> None:
        for rec in self.store.list_requests():
            if rec.status != STATUS_QUEUED:
                continue
            if rec.request_id in self._jobs:
                continue
            job = _Job(rec.request_id, rec.seed, rec.length,
                       rec.prompt_token_ids)
            self._jobs[rec.request_id] = job
            self.store.mark_status(rec.request_id, STATUS_RUNNING)
            log.info("picked up %s (length=%d, seed=%d)",
                     rec.request_id, rec.length, rec.seed)

    def _prime_jobs(self) -> None:
        for job in self._jobs.values():
            if not job.prompt_primed:
                self._prime_without_rng(job)
                self.store.mark_status(job.request_id, STATUS_RUNNING)

    def _prime_without_rng(self, job: _Job) -> None:
        """Run prompt tokens through the RNN using deterministic argmax-free
        forward only; sampling RNG is untouched so the generated stream is a
        pure function of the user seed."""
        for tid in job.prompt_token_ids:
            job.state.prev = np.array([tid], dtype=np.int64)
            # Forward only; discard probs, no RNG call.
            forward(self.weights, job.state)
        job.prompt_primed = True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._pickup_queued()
                self._prime_jobs()
                active = [j for j in self._jobs.values() if not j.done]
                if not active:
                    self._wake.wait(timeout=self.tick_interval)
                    self._wake.clear()
                    # Drop fully-finished jobs while idle; their durable
                    # record lives in SQLite, so keeping them would only
                    # grow memory without bound over the process lifetime.
                    for rid in [k for k, j in self._jobs.items() if j.done]:
                        del self._jobs[rid]
                    continue
                self._advance_batch(active)
                self._wake.clear()
                # Pace generation: one batched step per tick. The wait is
                # interruptible, so a newly submitted request (which sets
                # _wake via notify_new_request) joins the batch promptly.
                self._wake.wait(timeout=self.tick_interval)
            except Exception:  # pragma: no cover - defensive
                log.exception("generation tick failed")
                for job in self._jobs.values():
                    if not job.done:
                        try:
                            self._flush(job, STATUS_FAILED)
                        except Exception:
                            log.exception("flush after failure failed")
                self._stop.wait(timeout=0.5)

    def _advance_batch(self, active: list[_Job]) -> None:
        # Stable order (insertion order of the dict) so a given request
        # always occupies the same batch slot for its whole lifetime.
        states = [j.state for j in active]
        rngs = [j.rng for j in active]
        batch_state = RNNState(
            hidden=np.concatenate([s.hidden for s in states], axis=0),
            prev=np.concatenate([s.prev for s in states], axis=0),
        )
        ids = step_batch(self.weights, batch_state, rngs)
        batch_size = len(active)
        for i, job in enumerate(active):
            job.state.hidden = batch_state.hidden[i:i + 1].copy()
            job.state.prev = batch_state.prev[i:i + 1].copy()
            job.pending.append(int(ids[i]))
            job.since_flush += 1
            produced = job.next_seq + len(job.pending) - 1
            # Sampling is complete: start (or refresh) the watchdog clock
            # for this token before any SQLite commit is attempted.
            self.watchdog.record_step(job.request_id, produced, batch_size)
            if job.since_flush >= FLUSH_EVERY or produced >= job.length:
                # _flush marks the request done when the final token lands.
                self._flush(job, STATUS_RUNNING)
            if job.done:
                log.info("finished %s", job.request_id)
                # A clean finish can never be a commit stall.
                self.watchdog.on_job_end(job.request_id)

    def _flush(self, job: _Job, status: str) -> None:
        if not job.pending:
            self.store.mark_status(job.request_id, status)
            if status == STATUS_FAILED:
                self.watchdog.on_job_end(job.request_id)
            return
        first_seq = job.next_seq
        token_ids = list(job.pending)
        next_seq = first_seq + len(token_ids)
        rng_blob = np.frombuffer(
            pickle.dumps(job.rng.bit_generator.state), dtype=np.uint8
        )
        # Mark the in-flight save so a fired snapshot names this request;
        # the guard is released whether the write succeeds or raises.
        with self.watchdog.flush_in_progress(job.request_id):
            self.store.save_progress(
                job.request_id,
                token_ids=token_ids,
                first_seq=first_seq,
                rng_state=rng_blob,
                hidden=job.state.hidden[0],
                prev_id=int(job.state.prev[0]),
                next_seq=next_seq,
                status=STATUS_DONE if next_seq > job.length else status,
            )
        job.pending.clear()
        job.since_flush = 0
        job.next_seq = next_seq
        self.watchdog.on_commit(job.request_id, next_seq - 1)
        if next_seq > job.length:
            job.done = True
        if status == STATUS_FAILED:
            self.watchdog.on_job_end(job.request_id)
