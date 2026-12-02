"""Tests for the commit-stall watchdog.

Covers:

* normal completion reports ``not_triggered``;
* a blocked SQLite write in a mixed batch fires once, freezes the scene
  (last 16 decode steps with seq + actual batch size, max committed seq,
  the request whose progress save is in flight), and the scene stays
  readable through the in-memory API while the write lock is held;
* later progress never overwrites the frozen snapshot;
* saving a report survives a restart;
* a failing report save keeps the previous report and the in-memory
  snapshot, and a later retry succeeds.
"""

import json
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.db import STATUS_DONE, STATUS_FAILED, Store
from app.watchdog import RING_SIZE, Watchdog


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    from app.model import build_weights, save_weights

    d = tmp_path / "data"
    d.mkdir()
    save_weights(str(d / "weights.npz"), build_weights())
    monkeypatch.setenv("APP_DATA_DIR", str(d))
    monkeypatch.setenv("APP_WEIGHTS_PATH", str(d / "weights.npz"))
    return d


def make_client(data_dir, tick_interval="0.02"):
    import os

    from app.main import create_app

    os.environ["APP_TICK_INTERVAL"] = tick_interval
    app = create_app(
        data_dir=str(data_dir),
        weights_path=str(data_dir / "weights.npz"),
    )
    return TestClient(app)


def drain(client, request_id):
    seen = []
    after_seq = 0
    while True:
        resp = client.get(
            f"/api/requests/{request_id}/tokens",
            params={"after_seq": after_seq, "wait": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        seen.extend(data["tokens"])
        if data["tokens"]:
            after_seq = data["tokens"][-1]["seq"]
        if data["done"]:
            return seen


# ---------------------------------------------------------------------------
# Pure unit tests for the watchdog clock and snapshot freezing
# ---------------------------------------------------------------------------
def test_watchdog_fires_once_and_freezes_snapshot():
    wd = Watchdog(save_report=lambda report: None, poll_interval=0.005)
    wd.start()
    try:
        wd.arm("R000001", deadline_ms=80)
        # Two steps sampled; neither gets committed.
        wd.record_step("R000001", seq=1, batch_size=2)
        wd.record_step("R000001", seq=2, batch_size=2)

        deadline = time.time() + 3
        while time.time() < deadline:
            if wd.state()["status"] == "triggered":
                break
            time.sleep(0.01)
        state = wd.state()
        assert state["status"] == "triggered"
        snap = state["snapshot"]
        assert snap["request_id"] == "R000001"
        assert snap["oldest_uncommitted_seq"] == 1
        assert snap["max_committed_seq"] == 0
        assert [s["seq"] for s in snap["recent_steps"]] == [1, 2]
        assert {s["batch_size"] for s in snap["recent_steps"]} == {2}
        assert snap["oldest_wait_ms"] >= 80

        # Later steps/commits must never mutate the frozen scene.
        wd.record_step("R000001", seq=3, batch_size=1)
        wd.on_commit("R000001", 3)
        again = wd.state()
        assert again["snapshot"] == snap
        assert again["status"] == "triggered"
    finally:
        wd.stop()


def test_watchdog_ring_keeps_last_16_steps():
    wd = Watchdog(save_report=lambda report: None)
    wd.arm("R000001", deadline_ms=10_000)
    for seq in range(1, 21):
        wd.record_step("R000001", seq=seq, batch_size=3)
    state = wd.state()
    assert len(state["recent_steps"]) == RING_SIZE
    assert [s["seq"] for s in state["recent_steps"]] == list(range(5, 21))
    wd.stop()


def test_watchdog_commit_clears_pending_and_finish_is_not_triggered():
    wd = Watchdog(save_report=lambda report: None)
    wd.arm("R000001", deadline_ms=10_000)
    wd.record_step("R000001", seq=1, batch_size=1)
    wd.record_step("R000001", seq=2, batch_size=1)
    wd.on_commit("R000001", 2)
    state = wd.state()
    assert state["pending_tokens"] == []
    assert state["max_committed_seq"] == 2
    wd.on_job_end("R000001")
    assert wd.state()["status"] == "not_triggered"
    wd.stop()


def test_watchdog_ignores_other_requests():
    wd = Watchdog(save_report=lambda report: None)
    wd.arm("R000001", deadline_ms=10_000)
    wd.record_step("R000002", seq=1, batch_size=2)
    wd.on_commit("R000002", 1)
    state = wd.state()
    assert state["recent_steps"] == []
    assert state["max_committed_seq"] == 0
    wd.stop()


# ---------------------------------------------------------------------------
# End-to-end: mixed-batch write blockage
# ---------------------------------------------------------------------------
def test_mixed_batch_blocked_write_fires_and_scene_stays_readable(data_dir):
    client = make_client(data_dir)
    client.__enter__()
    block_released = threading.Event()
    block_entered = threading.Event()
    try:
        store: Store = client.app.state.store
        scheduler = client.app.state.scheduler
        original = store.save_progress
        original_report = store.save_watchdog_report

        def blocking_save(*args, **kwargs):
            block_entered.set()
            assert block_released.wait(timeout=15), "block never entered"
            return original(*args, **kwargs)

        def blocking_report_save(*args, **kwargs):
            # The write lock is still held by the stuck progress save, so
            # any other write must fail too rather than sneak through.
            if not block_released.is_set():
                raise sqlite3.OperationalError(
                    "database is locked (simulated)")
            return original_report(*args, **kwargs)

        store.save_progress = blocking_save
        store.save_watchdog_report = blocking_report_save
        # The watchdog captured the bound method at construction time.
        scheduler.watchdog._save_report = blocking_report_save

        # Two requests form a mixed batch.
        r1 = client.post(
            "/api/generate",
            json={"prompt": "the model continues", "seed": 101,
                  "length": 20},
        ).json()
        rid1 = r1["request_id"]
        r2 = client.post(
            "/api/generate",
            json={"prompt": "note restart", "seed": 202, "length": 20},
        ).json()
        rid2 = r2["request_id"]

        arm = client.post(
            "/api/watchdog/arm",
            json={"request_id": rid1, "deadline_ms": 300},
        )
        assert arm.status_code == 200
        assert arm.json()["status"] == "watching"

        assert block_entered.wait(timeout=15), "worker never attempted a write"

        # While the SQLite write lock is effectively held by the stuck
        # worker, the watchdog scene must still be served from memory.
        deadline = time.time() + 10
        state = None
        while time.time() < deadline:
            resp = client.get("/api/watchdog")
            assert resp.status_code == 200
            state = resp.json()
            if state["status"] == "triggered":
                break
            time.sleep(0.02)
        assert state is not None and state["status"] == "triggered"

        snap = state["snapshot"]
        assert snap["request_id"] == rid1
        # A flush had committed some tokens before the block; the frozen
        # max-committed seq must match what the API reports as durable.
        durable = client.get(f"/api/requests/{rid1}").json()["saved_tokens"]
        assert snap["max_committed_seq"] == durable
        assert snap["flushing_request"] in (rid1, rid2)
        steps = snap["recent_steps"]
        assert 1 <= len(steps) <= RING_SIZE
        # Actual batch size per step is recorded faithfully: the watched
        # request may have run alone before the second one joined, then in
        # a batch of two afterwards. The mixed-batch phase must show up.
        assert {s["batch_size"] for s in steps} <= {1, 2}
        assert any(s["batch_size"] == 2 for s in steps), \
            "expected the watched request to share at least one mixed step"
        assert [s["seq"] for s in steps] == list(
            range(steps[0]["seq"], steps[-1]["seq"] + 1))

        # Repeated reads while still blocked return the identical frozen
        # scene; subsequent decode progress cannot rewrite it.
        frozen = json.dumps(state["snapshot"], sort_keys=True)
        time.sleep(0.3)
        again = client.get("/api/watchdog").json()
        assert json.dumps(again["snapshot"], sort_keys=True) == frozen

        # Saving while blocked must fail (write lock unavailable), yet the
        # scene and any previous report remain available.
        save_resp = client.post("/api/watchdog/save")
        assert save_resp.status_code == 500
        still = client.get("/api/watchdog").json()
        assert still["status"] == "triggered"
        assert json.dumps(still["snapshot"], sort_keys=True) == frozen

        # Release the stuck write: generation drains to completion and the
        # snapshot stays untouched.
        block_released.set()
        tokens1 = drain(client, rid1)
        tokens2 = drain(client, rid2)
        assert len(tokens1) == 20 and len(tokens2) == 20
        after = client.get("/api/watchdog").json()
        assert after["status"] == "triggered"
        assert json.dumps(after["snapshot"], sort_keys=True) == frozen

        # Now the report can be persisted.
        ok = client.post("/api/watchdog/save")
        assert ok.status_code == 200
        assert ok.json()["report"]["request_id"] == rid1
    finally:
        block_released.set()
        client.__exit__(None, None, None)


def test_watchdog_restart_loads_latest_saved_report(data_dir):
    with make_client(data_dir) as client:
        rid = client.post(
            "/api/generate",
            json={"prompt": "persistent note", "seed": 555, "length": 8},
        ).json()["request_id"]
        # Generous deadline: flushes happen every 4 ticks (~80 ms), so a
        # healthy run never times out.
        client.post("/api/watchdog/arm",
                    json={"request_id": rid, "deadline_ms": 2000})
        drain(client, rid)
        assert client.get("/api/watchdog").json()["status"] == \
            "not_triggered"

    # Inject a triggered snapshot directly into the watchdog, then save it.
    with make_client(data_dir) as client:
        wd = client.app.state.scheduler.watchdog
        wd.arm("R000001", deadline_ms=50)
        wd.record_step("R000001", seq=1, batch_size=2)
        wd._pending[0].sampled_at -= 1.0  # force immediate timeout
        deadline = time.time() + 5
        while time.time() < deadline and wd.state()["status"] != "triggered":
            time.sleep(0.02)
        assert wd.state()["status"] == "triggered"
        resp = client.post("/api/watchdog/save")
        assert resp.status_code == 200

    # Fresh process against the same data dir: latest report is visible.
    with make_client(data_dir) as client:
        state = client.get("/api/watchdog").json()
        assert state["status"] == "disarmed"
        assert state["saved_report"] is not None
        assert state["saved_report"]["request_id"] == "R000001"
        assert state["saved_report"]["recent_steps"] == [
            {"seq": 1, "batch_size": 2}
        ]


def test_report_save_failure_keeps_previous_and_allows_retry(data_dir):
    client = make_client(data_dir)
    client.__enter__()
    try:
        wd: Watchdog = client.app.state.scheduler.watchdog
        store: Store = client.app.state.store

        # First, a successfully persisted "previous report".
        wd.arm("R000001", deadline_ms=50)
        wd.record_step("R000001", seq=1, batch_size=1)
        wd._pending[0].sampled_at -= 1.0
        deadline = time.time() + 5
        while time.time() < deadline and wd.state()["status"] != "triggered":
            time.sleep(0.02)
        assert client.post("/api/watchdog/save").status_code == 200
        previous = wd.state()["saved_report"]

        # New scene whose persistence fails.
        wd.arm("R000002", deadline_ms=50)
        wd.record_step("R000002", seq=7, batch_size=3)
        wd._pending[0].sampled_at -= 1.0
        deadline = time.time() + 5
        while time.time() < deadline and wd.state()["status"] != "triggered":
            time.sleep(0.02)
        snapshot_before = wd.state()["snapshot"]

        def failing_save(_report):
            raise sqlite3.OperationalError("disk I/O error simulated")

        wd._save_report = failing_save
        resp = client.post("/api/watchdog/save")
        assert resp.status_code == 500

        state = client.get("/api/watchdog").json()
        # In-memory scene retained; previous persisted report still shown.
        assert state["status"] == "triggered"
        assert state["snapshot"] == snapshot_before
        assert state["saved_report"] == previous
        # The failed attempt did not leave a row behind.
        assert store.latest_watchdog_report() == previous

        # Retry with a working writer succeeds.
        wd._save_report = store.save_watchdog_report
        ok = client.post("/api/watchdog/save")
        assert ok.status_code == 200
        assert ok.json()["report"]["request_id"] == "R000002"
        assert client.get("/api/watchdog").json()["saved_report"][
            "request_id"] == "R000002"
    finally:
        client.__exit__(None, None, None)


def test_arm_unknown_request_404_and_save_without_scene_409(data_dir):
    with make_client(data_dir) as client:
        resp = client.post(
            "/api/watchdog/arm",
            json={"request_id": "R999999", "deadline_ms": 100},
        )
        assert resp.status_code == 404

        assert client.post("/api/watchdog/save").status_code == 409

        rid = client.post(
            "/api/generate",
            json={"prompt": "note", "seed": 1, "length": 4},
        ).json()["request_id"]
        drain(client, rid)
        # Arm after the request already finished: completion is observed.
        client.post("/api/watchdog/arm",
                    json={"request_id": rid, "deadline_ms": 50})
        deadline = time.time() + 5
        while time.time() < deadline:
            status = client.get("/api/watchdog").json()["status"]
            if status == "not_triggered":
                break
            time.sleep(0.02)
        assert client.get("/api/watchdog").json()["status"] == \
            "not_triggered"
        assert client.post("/api/watchdog/save").status_code == 409
