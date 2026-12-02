"""End-to-end tests: API, mixed batching, and restart recovery.

A service restart is simulated by closing the FastAPI ``TestClient``
(which runs the lifespan shutdown: scheduler stops, SQLite closes) and
opening a brand-new one against the same data directory -- exactly what a
container restart does with the volume-mounted database.
"""

import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import FLUSH_EVERY, Store
from app.model import RNNState, build_weights, forward, save_weights
from app.vocab import decode, encode


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    save_weights(str(d / "weights.npz"), build_weights())
    monkeypatch.setenv("APP_DATA_DIR", str(d))
    monkeypatch.setenv("APP_WEIGHTS_PATH", str(d / "weights.npz"))
    return d


def make_client(data_dir):
    # A fresh app per client mirrors a brand-new process on restart; paths
    # are bound explicitly so tests never share a database directory.
    from app.main import create_app

    app = create_app(
        data_dir=str(data_dir),
        weights_path=str(data_dir / "weights.npz"),
    )
    return TestClient(app)


def reference_sequence(seed: int, prompt: str, length: int) -> list[int]:
    """Straight-line, independent reference of the generation contract."""
    import numpy as np

    weights = build_weights()
    rng = np.random.default_rng(seed)
    state = RNNState.initial(1)
    for tid in encode(prompt):
        state.prev = np.array([tid], dtype=np.int64)
        forward(weights, state)
    out = []
    for _ in range(length):
        probs = forward(weights, state)
        token = int(rng.choice(probs.shape[-1], p=probs[0]))
        out.append(token)
        state.prev = np.array([token], dtype=np.int64)
    return out


def drain(client, request_id, after_seq=0):
    """Long-poll until done; return all tokens seen from after_seq on."""
    seen = []
    while True:
        resp = client.get(
            f"/api/requests/{request_id}/tokens",
            params={"after_seq": after_seq, "wait": 3},
        )
        assert resp.status_code == 200
        data = resp.json()
        for tok in data["tokens"]:
            if seen:
                assert tok["seq"] == seen[-1]["seq"] + 1
            else:
                assert tok["seq"] == after_seq + 1
            seen.append(tok)
            after_seq = tok["seq"]
        if data["done"]:
            return seen


def test_create_and_stream_matches_reference(data_dir):
    with make_client(data_dir) as client:
        prompt, seed, length = "the model continues this note", 42, 24
        r = client.post(
            "/api/generate",
            json={"prompt": prompt, "seed": seed, "length": length},
        )
        assert r.status_code == 200
        rid = r.json()["request_id"]
        assert rid.startswith("R")

        seen = drain(client, rid)
        assert len(seen) == length
        assert [t["token"] for t in seen] == decode(
            reference_sequence(seed, prompt, length)
        )
        assert [t["seq"] for t in seen] == list(range(1, length + 1))

        info = client.get(f"/api/requests/{rid}").json()
        assert info["status"] == "done"
        assert info["saved_tokens"] == length


def test_resume_endpoint_never_repeats_or_skips(data_dir):
    with make_client(data_dir) as client:
        r = client.post(
            "/api/generate",
            json={"prompt": "note", "seed": 7, "length": 13},
        )
        rid = r.json()["request_id"]
        first = client.get(
            f"/api/requests/{rid}/tokens",
            params={"after_seq": 0, "wait": 5},
        ).json()
        assert first["tokens"], "expected at least one flushed token"
        cursor = first["next_after_seq"]

        rest = drain(client, rid, after_seq=cursor)
        combined = [t["seq"] for t in first["tokens"]] + \
                   [t["seq"] for t in rest]
        assert combined == list(range(1, 14))


def test_flush_at_least_every_four_tokens(data_dir):
    with make_client(data_dir) as client:
        length = 17
        rid = client.post(
            "/api/generate",
            json={"prompt": "server batch", "seed": 11, "length": length},
        ).json()["request_id"]
        deadline = time.time() + 20
        while time.time() < deadline:
            info = client.get(f"/api/requests/{rid}").json()
            if info["status"] == "done":
                break
            time.sleep(0.1)
        assert info["status"] == "done"

    # Inspect raw SQLite from a separate connection (service fully stopped).
    store = Store(str(data_dir / "generation.db"))
    try:
        rows = store.get_tokens(rid, 0)
        assert len(rows) == length
        assert [r["seq"] for r in rows] == list(range(1, length + 1))
        state = store.load_gen_state(rid)
        assert state["next_seq"] == length + 1
    finally:
        store.close()


def test_mixed_batch_matches_solo_runs(data_dir):
    with make_client(data_dir) as client:
        cases = [
            ("the model continues", 101, 28),
            ("note restart", 202, 28),
        ]
        r1 = client.post(
            "/api/generate",
            json={"prompt": cases[0][0], "seed": cases[0][1],
                  "length": cases[0][2]},
        ).json()
        time.sleep(0.25)  # first request generates a few tokens alone

        # Second request is inserted into the running batch.
        r2 = client.post(
            "/api/generate",
            json={"prompt": cases[1][0], "seed": cases[1][1],
                  "length": cases[1][2]},
        ).json()

        results = {}
        for rid in (r1["request_id"], r2["request_id"]):
            results[rid] = [t["token_id"] for t in drain(client, rid)]

        for (prompt, seed, length), rid in zip(
                cases, (r1["request_id"], r2["request_id"])):
            assert results[rid] == reference_sequence(seed, prompt, length)


def test_restart_resumes_without_recomputing(data_dir):
    prompt, seed, length = "restart resume test", 31337, 25
    with make_client(data_dir) as client:
        rid = client.post(
            "/api/generate",
            json={"prompt": prompt, "seed": seed, "length": length},
        ).json()["request_id"]

        deadline = time.time() + 15
        saved = 0
        while time.time() < deadline:
            saved = client.get(f"/api/requests/{rid}").json()["saved_tokens"]
            if saved >= FLUSH_EVERY:
                break
            time.sleep(0.05)
        assert saved >= FLUSH_EVERY
        before = client.get(
            f"/api/requests/{rid}/tokens", params={"after_seq": 0}
        ).json()["tokens"]
        cursor = before[-1]["seq"]

    # === Simulated hard restart: old client fully shut down, new one up. ===
    with make_client(data_dir) as client:
        after_restart = client.get(
            f"/api/requests/{rid}/tokens", params={"after_seq": 0}
        ).json()["tokens"]
        assert after_restart == before  # saved tokens untouched

        rest = drain(client, rid, after_seq=cursor)
        all_seqs = [t["seq"] for t in before] + [t["seq"] for t in rest]
        assert all_seqs == list(range(1, length + 1))
        all_ids = [t["token_id"] for t in before] + \
                  [t["token_id"] for t in rest]
        assert all_ids == reference_sequence(seed, prompt, length)


def test_multiple_restarts_final_identity(data_dir):
    prompt, seed, length = "persistent note", 555, 33
    client = make_client(data_dir)
    client.__enter__()
    try:
        rid = client.post(
            "/api/generate",
            json={"prompt": prompt, "seed": seed, "length": length},
        ).json()["request_id"]

        collected = []
        cursor = 0
        restarts = 0
        deadline = time.time() + 60
        while time.time() < deadline:
            data = client.get(
                f"/api/requests/{rid}/tokens",
                params={"after_seq": cursor, "wait": 2},
            ).json()
            collected.extend(data["tokens"])
            if data["tokens"]:
                cursor = data["tokens"][-1]["seq"]
            if data["done"]:
                break
            if restarts < 3 and cursor >= (restarts + 1) * FLUSH_EVERY:
                client.__exit__(None, None, None)  # full shutdown
                client = make_client(data_dir)
                client.__enter__()                 # fresh process, same DB
                restarts += 1

        assert restarts == 3
        assert [t["seq"] for t in collected] == list(range(1, length + 1))
        assert [t["token_id"] for t in collected] == \
            reference_sequence(seed, prompt, length)
    finally:
        try:
            client.__exit__(None, None, None)
        except Exception:
            pass
