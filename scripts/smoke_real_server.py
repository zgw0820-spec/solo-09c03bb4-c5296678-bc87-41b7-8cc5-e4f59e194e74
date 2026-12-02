"""Black-box smoke test against a real uvicorn process over HTTP.

Used locally because the sandbox has no Docker daemon; it exercises the
same entrypoint as the container (uvicorn app.main:app) with a real
thread pool, so long-polling and the background worker behave exactly as
under docker compose.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Make the project and separately-installed dependency dir importable
# even under -I.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_EXTRA = os.environ.get("SMOKE_PYLIBS")
if _EXTRA and _EXTRA not in sys.path:
    sys.path.insert(0, _EXTRA)

import httpx


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(data_dir: Path, port: int) -> subprocess.Popen:
    env = os.environ.copy()
    extra = env.get("SMOKE_PYLIBS", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + extra if extra else "")
    env["APP_DATA_DIR"] = str(data_dir)
    env["APP_WEIGHTS_PATH"] = str(data_dir / "weights.npz")
    # Slow the worker so the test can reliably kill it mid-generation.
    env["APP_TICK_INTERVAL"] = os.environ.get("APP_TICK_INTERVAL", "0.25")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/api/requests", timeout=2)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(0.3)
    out = proc.stdout.read() if proc.stdout else ""
    raise RuntimeError(f"server did not start:\n{out}")


def drain(client, base, rid, after_seq=0):
    seen = []
    while True:
        r = client.get(
            f"{base}/api/requests/{rid}/tokens",
            params={"after_seq": after_seq, "wait": 5}, timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        for tok in data["tokens"]:
            if seen:
                assert tok["seq"] == seen[-1]["seq"] + 1
            else:
                assert tok["seq"] == after_seq + 1
            seen.append(tok)
            after_seq = tok["seq"]
        if data["done"]:
            return seen


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="note-smoke-"))
    data_dir = work / "data"
    data_dir.mkdir()
    port = _free_port()
    base = f"http://127.0.0.1:{port}"

    # Build weights up front (the image normally bakes these in).
    build_env = {**os.environ,
                 "PYTHONPATH": str(ROOT) +
                 (os.pathsep + os.environ.get("SMOKE_PYLIBS", "")
                  if os.environ.get("SMOKE_PYLIBS") else "")}
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_weights.py"),
         str(data_dir / "weights.npz")],
        check=True, env=build_env,
    )

    proc = start_server(data_dir, port)
    failures: list[str] = []
    try:
        with httpx.Client() as client:
            # 1. Two requests: first alone, then insert a second (mixed batch).
            r1 = client.post(
                f"{base}/api/generate",
                json={"prompt": "the model continues", "seed": 101,
                      "length": 28}, timeout=10,
            ).raise_for_status().json()
            time.sleep(0.4)  # let request 1 run alone for a few ticks
            r2 = client.post(
                f"{base}/api/generate",
                json={"prompt": "note restart", "seed": 202, "length": 28},
                timeout=10,
            ).raise_for_status().json()

            seqs = {}
            for rid in (r1["request_id"], r2["request_id"]):
                seqs[rid] = drain(client, base, rid)

            # Compare against independent straight-line reference.
            sys.path.insert(0, str(ROOT))
            from tests.test_api_restart import reference_sequence
            from app.vocab import decode

            for (prompt, seed, length), rid in (
                (("the model continues", 101, 28), r1["request_id"]),
                (("note restart", 202, 28), r2["request_id"]),
            ):
                got = [t["token_id"] for t in seqs[rid]]
                ref = reference_sequence(seed, prompt, length)
                ok = got == ref
                print(f"[mixed-batch] {rid}: {'PASS' if ok else 'FAIL'} "
                      f"({len(got)} tokens)")
                if not ok:
                    failures.append(f"mixed batch mismatch for {rid}")
                assert [t["seq"] for t in seqs[rid]] == list(
                    range(1, length + 1))

            # 2. Resume from a cursor: no dup, no gap.
            rid = r1["request_id"]
            page = client.get(
                f"{base}/api/requests/{rid}/tokens",
                params={"after_seq": 0, "wait": 5}, timeout=15,
            ).json()
            cursor = page["next_after_seq"]
            rest = drain(client, base, rid, after_seq=cursor)
            all_seq = [t["seq"] for t in page["tokens"]] + \
                      [t["seq"] for t in rest]
            ok = all_seq == list(range(1, 29))
            print(f"[resume-cursor] {'PASS' if ok else 'FAIL'} "
                  f"(cursor={cursor}, total={len(all_seq)})")
            if not ok:
                failures.append("resume cursor gap/dup")

        # 3. Restart mid-generation and verify continuation from SQLite.
        with httpx.Client() as client:
            r3 = client.post(
                f"{base}/api/generate",
                json={"prompt": "restart resume test", "seed": 31337,
                      "length": 60}, timeout=10,
            ).raise_for_status().json()
            rid = r3["request_id"]
            # Kill as soon as one flushed chunk (4 tokens) is durable,
            # well before the 60-token request can finish.
            saved = 0
            deadline = time.time() + 15
            while time.time() < deadline:
                saved = client.get(
                    f"{base}/api/requests/{rid}", timeout=5
                ).json()["saved_tokens"]
                if saved >= 4:
                    break
                time.sleep(0.02)
            assert saved < 60, "request finished before restart could happen"
            before = client.get(
                f"{base}/api/requests/{rid}/tokens",
                params={"after_seq": 0}, timeout=5,
            ).json()["tokens"]
            cursor = before[-1]["seq"]
            print(f"[restart] killing server at {cursor} saved tokens "
                  f"(of 60)")

        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
        proc = start_server(data_dir, port)

        with httpx.Client() as client:
            untouched = client.get(
                f"{base}/api/requests/{rid}/tokens",
                params={"after_seq": 0}, timeout=5,
            ).json()["tokens"]
            ok = untouched == before
            print(f"[restart] saved tokens unchanged: "
                  f"{'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append("saved tokens changed after restart")

            rest = drain(client, base, rid, after_seq=cursor)
            all_ids = [t["token_id"] for t in before] + \
                      [t["token_id"] for t in rest]
            all_seq = [t["seq"] for t in before] + \
                      [t["seq"] for t in rest]
            from tests.test_api_restart import reference_sequence
            ref = reference_sequence(31337, "restart resume test", 60)
            ok_seq = all_seq == list(range(1, 61))
            ok_ids = all_ids == ref
            print(f"[restart] seq continuity: {'PASS' if ok_seq else 'FAIL'}; "
                  f"token identity vs uninterrupted run: "
                  f"{'PASS' if ok_ids else 'FAIL'}")
            if not ok_seq:
                failures.append("post-restart seq gap/dup")
            if not ok_ids:
                failures.append("post-restart token mismatch")

        # 4. Multiple restarts during one request; final sequence must still
        #    equal the uninterrupted reference token by token.
        with httpx.Client() as client:
            r4 = client.post(
                f"{base}/api/generate",
                json={"prompt": "persistent note", "seed": 555, "length": 40},
                timeout=10,
            ).raise_for_status().json()
            rid = r4["request_id"]
            collected: list[dict] = []
            cursor = 0
            restarts = 0
            deadline = time.time() + 120
            while time.time() < deadline:
                data = client.get(
                    f"{base}/api/requests/{rid}/tokens",
                    params={"after_seq": cursor, "wait": 3}, timeout=10,
                ).json()
                collected.extend(data["tokens"])
                if data["tokens"]:
                    cursor = data["tokens"][-1]["seq"]
                if data["done"]:
                    break
                if restarts < 3 and cursor >= (restarts + 1) * 8:
                    print(f"[multi-restart] restart #{restarts + 1} "
                          f"at seq {cursor}")
                    os.kill(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=20)
                    proc = start_server(data_dir, port)
                    restarts += 1
            from tests.test_api_restart import reference_sequence
            ref = reference_sequence(555, "persistent note", 40)
            got = [t["token_id"] for t in collected]
            seqs = [t["seq"] for t in collected]
            ok_seq = seqs == list(range(1, 41))
            ok_ids = got == ref
            print(f"[multi-restart] restarts={restarts}; "
                  f"seq continuity: {'PASS' if ok_seq else 'FAIL'}; "
                  f"identity: {'PASS' if ok_ids else 'FAIL'}")
            if restarts != 3:
                failures.append(f"expected 3 restarts, did {restarts}")
            if not ok_seq:
                failures.append("multi-restart seq gap/dup")
            if not ok_ids:
                failures.append("multi-restart token mismatch")
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    print("\n=== SMOKE RESULT ===")
    if failures:
        print("FAIL:", "; ".join(failures))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
