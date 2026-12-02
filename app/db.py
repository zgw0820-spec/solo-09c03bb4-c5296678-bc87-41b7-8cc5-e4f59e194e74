"""SQLite persistence for requests, generated tokens and generation state.

Everything needed to resume a request after a process restart is stored
here: the generated tokens (ordered by an unbroken ``seq``), the RNG
state and the RNN hidden state. No already-generated token is ever
recomputed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass

import numpy as np

from .vocab import decode, encode

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"

# Tokens are persisted at least once every FLUSH_EVERY generated tokens.
FLUSH_EVERY = 4


@dataclass
class RequestRecord:
    request_id: str
    prompt: str
    seed: int
    length: int
    status: str
    prompt_token_ids: list[int]


class Store:
    """Thread-safe SQLite wrapper. All access goes through one lock."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    prompt TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    length INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    prompt_token_ids TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tokens (
                    request_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    token_id INTEGER NOT NULL,
                    PRIMARY KEY (request_id, seq),
                    FOREIGN KEY (request_id) REFERENCES requests(request_id)
                );
                CREATE TABLE IF NOT EXISTS gen_state (
                    request_id TEXT PRIMARY KEY,
                    rng_state BLOB NOT NULL,
                    hidden BLOB NOT NULL,
                    prev_id INTEGER NOT NULL,
                    next_seq INTEGER NOT NULL,
                    FOREIGN KEY (request_id) REFERENCES requests(request_id)
                );
                CREATE TABLE IF NOT EXISTS watchdog_reports (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    report TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def create_request(self, prompt: str, seed: int, length: int) -> RequestRecord:
        prompt_ids = encode(prompt)
        with self._cond:
            cur = self._conn.execute(
                "INSERT INTO requests (request_id, prompt, seed, length, "
                "status, prompt_token_ids) VALUES (?, ?, ?, ?, ?, ?)",
                ("", prompt, int(seed), int(length), STATUS_QUEUED,
                 json.dumps(prompt_ids)),
            )
            rowid = cur.lastrowid
            request_id = f"R{rowid:06d}"
            self._conn.execute(
                "UPDATE requests SET request_id = ? WHERE rowid = ?",
                (request_id, rowid),
            )
            self._conn.commit()
        return RequestRecord(request_id, prompt, int(seed), int(length),
                             STATUS_QUEUED, prompt_ids)

    def mark_status(self, request_id: str, status: str) -> None:
        with self._cond:
            self._conn.execute(
                "UPDATE requests SET status = ? WHERE request_id = ?",
                (status, request_id),
            )
            self._conn.commit()
            self._cond.notify_all()

    def save_progress(
        self,
        request_id: str,
        token_ids: list[int],
        first_seq: int,
        rng_state,
        hidden,
        prev_id: int,
        next_seq: int,
        status: str,
    ) -> None:
        """Atomically persist new tokens and the generation state.

        ``token_ids`` are stored with seq = first_seq, first_seq+1, ...
        The upsert makes a retry/crash mid-write safe: the same (id, seq)
        always carries the same token id.
        """
        rows = [(request_id, first_seq + i, int(tid))
                for i, tid in enumerate(token_ids)]
        rng_blob = np.asarray(rng_state, dtype=np.uint8).tobytes()
        hidden_blob = np.asarray(hidden, dtype=np.float64).tobytes()
        with self._cond:
            self._conn.executemany(
                "INSERT INTO tokens (request_id, seq, token_id) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(request_id, seq) DO UPDATE SET "
                "token_id = excluded.token_id",
                rows,
            )
            self._conn.execute(
                "INSERT INTO gen_state (request_id, rng_state, hidden, "
                "prev_id, next_seq) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(request_id) DO UPDATE SET "
                "rng_state = excluded.rng_state, hidden = excluded.hidden, "
                "prev_id = excluded.prev_id, next_seq = excluded.next_seq",
                (request_id, rng_blob, hidden_blob, int(prev_id), int(next_seq)),
            )
            self._conn.execute(
                "UPDATE requests SET status = ? WHERE request_id = ?",
                (status, request_id),
            )
            self._conn.commit()
            self._cond.notify_all()

    # ------------------------------------------------------------------
    def get_request(self, request_id: str) -> RequestRecord | None:

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM requests WHERE request_id = ?", (request_id,)
            ).fetchone()
        if row is None:
            return None
        return RequestRecord(
            row["request_id"], row["prompt"], row["seed"], row["length"],
            row["status"], json.loads(row["prompt_token_ids"]),
        )

    def list_requests(self) -> list[RequestRecord]:

        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM requests ORDER BY rowid"
            ).fetchall()
        return [
            RequestRecord(r["request_id"], r["prompt"], r["seed"], r["length"],
                          r["status"], json.loads(r["prompt_token_ids"]))
            for r in rows
        ]

    def load_gen_state(self, request_id: str):

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM gen_state WHERE request_id = ?", (request_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "rng_state": np.frombuffer(row["rng_state"], dtype=np.uint8),
            "hidden": np.frombuffer(row["hidden"],
                                    dtype=np.float64).reshape(1, -1),
            "prev_id": int(row["prev_id"]),
            "next_seq": int(row["next_seq"]),
        }

    def get_tokens(self, request_id: str, after_seq: int) -> list[dict]:
        """Return saved tokens with seq strictly greater than ``after_seq``."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, token_id FROM tokens WHERE request_id = ? "
                "AND seq > ? ORDER BY seq",
                (request_id, int(after_seq)),
            ).fetchall()
        ids = [r["token_id"] for r in rows]
        words = decode(ids)
        return [
            {"seq": int(r["seq"]), "token_id": int(r["token_id"]), "token": word}
            for r, word in zip(rows, words)
        ]

    def read_snapshot(self, request_id: str, after_seq: int) -> dict:
        """Read request status and the requested token page in one lock.

        The two reads are atomic relative to a worker flush, so a caller
        never sees a status (e.g. ``done``) that is ahead of the tokens
        visible in the same response.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None
            rows = self._conn.execute(
                "SELECT seq, token_id FROM tokens WHERE request_id = ? "
                "AND seq > ? ORDER BY seq",
                (request_id, int(after_seq)),
            ).fetchall()
        ids = [r["token_id"] for r in rows]
        words = decode(ids)
        return {
            "status": row["status"],
            "tokens": [
                {"seq": int(r["seq"]), "token_id": int(r["token_id"]),
                 "token": word}
                for r, word in zip(rows, words)
            ],
        }

    def max_seq(self, request_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS m FROM tokens WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return int(row["m"])

    def wait_for_new_tokens(
        self, request_id: str, after_seq: int, timeout: float
    ) -> bool:
        """Block until a token with seq > after_seq exists or timeout.

        Returns True if new tokens are available. Spurious wakeups are
        re-checked inside the wait, so a flush that does not advance past
        ``after_seq`` cannot make this return early.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while self.max_seq(request_id) <= after_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    # ------------------------------------------------------------------
    # Watchdog crime-scene reports (separate table, own failure surface)
    # ------------------------------------------------------------------
    def save_watchdog_report(self, report: dict) -> None:
        """Persist one triggered watchdog snapshot.

        Goes through the same lock/connection as generation writes, so a
        blocked or failing SQLite write surfaces here as an exception the
        caller can retry; the in-memory snapshot is owned by the watchdog
        and is never altered by a failure.
        """
        with self._cond:
            self._conn.execute(
                "INSERT INTO watchdog_reports "
                "(request_id, report, created_at) VALUES (?, ?, ?)",
                (str(report["request_id"]), json.dumps(report),
                 float(report.get("triggered_at", time.time()))),
            )
            self._conn.commit()

    def latest_watchdog_report(self) -> dict | None:
        """Return the most recently persisted watchdog report, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT report FROM watchdog_reports "
                "ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["report"])
