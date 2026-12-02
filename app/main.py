"""FastAPI application: generation trial page plus JSON API."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .db import (
    STATUS_DONE,
    STATUS_FAILED,
    Store,
)
from .model import WEIGHTS_FILE, build_weights, save_weights
from .scheduler import Scheduler

log = logging.getLogger("uvicorn.error")


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    seed: int = Field(ge=0, le=2**63 - 1)
    length: int = Field(ge=1, le=512)


class WatchdogArmRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    deadline_ms: int = Field(ge=1, le=600_000)


class GenerateResponse(BaseModel):
    request_id: str
    status: str


def create_app(
    data_dir: str | os.PathLike | None = None,
    weights_path: str | os.PathLike | None = None,
) -> FastAPI:
    """Application factory.

    All paths are bound at construction time, so a fresh app (as built by a
    new process / restart) never inherits another instance's database.
    """
    data_path = Path(data_dir) if data_dir else Path(
        os.environ.get("APP_DATA_DIR", "/data")
    )
    weights = Path(weights_path) if weights_path else Path(
        os.environ.get(
            "APP_WEIGHTS_PATH",
            str(Path(__file__).resolve().parent / WEIGHTS_FILE),
        )
    )
    db_path = data_path / "generation.db"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO)
        data_path.mkdir(parents=True, exist_ok=True)
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            log.info("building deterministic weights at %s", weights)
            save_weights(str(weights), build_weights())
        store = Store(str(db_path))
        tick = float(os.environ.get("APP_TICK_INTERVAL", "0.05"))
        scheduler = Scheduler(store, str(weights), tick_interval=tick)
        scheduler.start()
        app.state.store = store
        app.state.scheduler = scheduler
        try:
            yield
        finally:
            scheduler.stop()
            store.close()

    application = FastAPI(title="Note Continuation Service",
                          lifespan=lifespan)

    @application.post("/api/generate", response_model=GenerateResponse)
    def create_generation(req: GenerateRequest):
        store: Store = application.state.store
        record = store.create_request(req.prompt, req.seed, req.length)
        application.state.scheduler.notify_new_request()
        return GenerateResponse(request_id=record.request_id,
                                status=record.status)

    @application.get("/api/requests/{request_id}")
    def get_request(request_id: str):
        store: Store = application.state.store
        rec = store.get_request(request_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="request not found")
        return {
            "request_id": rec.request_id,
            "prompt": rec.prompt,
            "seed": rec.seed,
            "length": rec.length,
            "status": rec.status,
            "saved_tokens": store.max_seq(request_id),
        }

    @application.get("/api/requests")
    def list_requests():
        store: Store = application.state.store
        return [
            {
                "request_id": r.request_id,
                "prompt": r.prompt,
                "seed": r.seed,
                "length": r.length,
                "status": r.status,
                "saved_tokens": store.max_seq(r.request_id),
            }
            for r in store.list_requests()
        ]

    @application.get("/api/requests/{request_id}/tokens")
    def get_tokens(
        request_id: str,
        after_seq: int = Query(0, ge=0),
        wait: float = Query(0.0, ge=0.0, le=30.0),
    ):
        """Read saved tokens with seq > after_seq.

        With ``wait`` > 0 the call long-polls until new tokens arrive, so
        the web page can resume by simply re-issuing this call with the
        last seq it has seen: tokens are never duplicated or skipped.
        """
        store: Store = application.state.store
        rec = store.get_request(request_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="request not found")

        # Long-poll while the request is still alive (queued or running);
        # only done/failed requests may legitimately return no new tokens.
        if (wait and store.max_seq(request_id) <= after_seq
                and rec.status not in (STATUS_DONE, STATUS_FAILED)):
            store.wait_for_new_tokens(request_id, after_seq, min(wait, 10.0))

        # Read status and tokens in one consistent snapshot; a finished
        # request must expose every generated token, so if the worker's
        # final flush has not become visible yet we re-check briefly.
        deadline = time.monotonic() + (min(wait, 10.0) if wait else 0.0)
        while True:
            snapshot = store.read_snapshot(request_id, after_seq)
            if snapshot is None:  # deleted between the two checks
                raise HTTPException(status_code=404,
                                    detail="request not found")
            if (snapshot["status"] != STATUS_DONE
                    or store.max_seq(request_id) >= rec.length
                    or time.monotonic() >= deadline):
                break
            store.wait_for_new_tokens(
                request_id, after_seq,
                max(deadline - time.monotonic(), 0.01),
            )

        return {
            "request_id": request_id,
            "status": snapshot["status"],
            "next_after_seq": (snapshot["tokens"][-1]["seq"]
                               if snapshot["tokens"] else after_seq),
            "tokens": snapshot["tokens"],
            "done": snapshot["status"] == STATUS_DONE,
            "failed": snapshot["status"] == STATUS_FAILED,
        }

    # ------------------------------------------------------------------
    # Commit-stall watchdog
    # ------------------------------------------------------------------
    @application.post("/api/watchdog/arm")
    def arm_watchdog(req: WatchdogArmRequest):
        store: Store = application.state.store
        rec = store.get_request(req.request_id)
        if rec is None:
            raise HTTPException(status_code=404,
                                detail="request not found")
        watchdog = application.state.scheduler.watchdog
        state = watchdog.arm(req.request_id, req.deadline_ms)
        # Arming against an already finished request: there is nothing left
        # to stall, so report "not triggered" straight away.
        if rec.status in (STATUS_DONE, STATUS_FAILED):
            watchdog.mark_not_triggered()
            state = watchdog.state()
        return state

    @application.get("/api/watchdog")
    def get_watchdog():
        # Pure in-memory read: must not take the SQLite lock, so the scene
        # stays inspectable while a worker write is blocked.
        return application.state.scheduler.watchdog.state()

    @application.post("/api/watchdog/save")
    def save_watchdog_report():
        watchdog = application.state.scheduler.watchdog
        state = watchdog.state()
        if state["status"] != "triggered" or state["snapshot"] is None:
            raise HTTPException(
                status_code=409,
                detail="no triggered snapshot to save",
            )
        try:
            report = watchdog.save_snapshot()
        except Exception as exc:  # SQLite failure: keep scene, allow retry
            log.exception("watchdog report save failed")
            raise HTTPException(status_code=500,
                                detail=f"save failed: {exc}")
        return {"saved": True, "report": report}

    @application.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    return application


# Module-level instance used by ``uvicorn app.main:app`` in the container.
app = create_app()


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>笔记续写 · 试跑页</title>
<style>
  body { font-family: system-ui, "Segoe UI", sans-serif; margin: 2rem;
         max-width: 900px; color: #1a1a1a; }
  h1 { font-size: 1.4rem; }
  fieldset { border: 1px solid #ccc; border-radius: 8px; padding: 1rem;
             margin-bottom: 1rem; }
  label { display: inline-block; margin-right: 1rem; }
  input, textarea { font: inherit; padding: .35rem .5rem; }
  textarea { width: 100%; box-sizing: border-box; }
  button { padding: .45rem 1rem; font: inherit; cursor: pointer; }
  .out { white-space: pre-wrap; background: #f6f6f6; border-radius: 8px;
         padding: 1rem; min-height: 4rem; line-height: 1.6; }
  .meta { color: #555; font-size: .9rem; margin-top: .5rem; }
  .err { color: #b00020; }
  .seq { color: #888; font-size: .75rem; }
  .pill { display: inline-block; padding: .1rem .5rem; border-radius: 999px;
          background: #e8eefc; margin-left: .5rem; font-size: .8rem; }
</style>
</head>
<body>
<h1>笔记续写试跑页 <span id="statusPill" class="pill">空闲</span></h1>

<fieldset>
  <legend>新建生成请求</legend>
  <p><label>提示词</label></p>
  <textarea id="prompt" rows="3">the model can continue this note</textarea>
  <p>
    <label>种子 <input id="seed" type="number" value="42" min="0"
           style="width:120px"></label>
    <label>生成长度（token 数）
           <input id="length" type="number" value="20" min="1" max="512"
           style="width:100px"></label>
    <button id="goBtn">提交并流式读取</button>
  </p>
</fieldset>

<fieldset>
  <legend>断点续读（输入请求号和最后收到的序号）</legend>
  <p>
    <label>请求号 <input id="rid" style="width:140px"
           placeholder="R000001"></label>
    <label>最后收到的序号 <input id="lastSeq" type="number" value="0"
           min="0" style="width:120px"></label>
    <button id="resumeBtn">续读已保存 token</button>
  </p>
</fieldset>

<fieldset>
  <legend>提交停滞看门狗（续写迟迟不刷新时启用）</legend>
  <p>
    <label>正在生成的请求号
           <input id="wdRid" style="width:140px" placeholder="R000001"></label>
    <label>落盘时限（毫秒）
           <input id="wdDeadline" type="number" value="500" min="1"
           max="600000" style="width:120px"></label>
    <button id="wdArmBtn">开启监控</button>
    <button id="wdRefreshBtn">刷新现场</button>
    <button id="wdSaveBtn">保存现场</button>
  </p>
  <div id="wdOut" class="out" style="min-height:3rem">未开启监控。</div>
</fieldset>

<div id="output" class="out"></div>
<div id="meta" class="meta"></div>

<script>
let pollTimer = null;

function setStatus(text) { document.getElementById("statusPill").textContent = text; }
function setError(text) {
  document.getElementById("meta").innerHTML =
    '<span class="err">' + text + '</span>';
}

async function streamRequest(rid, lastSeq) {
  // Resumable long-poll loop: each call asks only for seq > lastSeq,
  // so restarts cannot duplicate or skip tokens.
  const out = document.getElementById("output");
  const meta = document.getElementById("meta");
  for (;;) {
    let data;
    try {
      const resp = await fetch(`/api/requests/${rid}/tokens` +
        `?after_seq=${lastSeq}&wait=8`);
      if (!resp.ok) { setError("HTTP " + resp.status); return; }
      data = await resp.json();
    } catch (e) {
      // Server restarted: back off and retry with the same cursor.
      meta.textContent = `连接中断，2 秒后凭请求号 ${rid} 与序号 ${lastSeq} 自动重连…`;
      await new Promise(r => setTimeout(r, 2000));
      continue;
    }
    for (const t of data.tokens) {
      const span = document.createElement("span");
      span.textContent = t.token + " ";
      span.title = "seq=" + t.seq;
      out.appendChild(span);
      lastSeq = t.seq;
    }
    document.getElementById("rid").value = rid;
    document.getElementById("lastSeq").value = lastSeq;
    setStatus(data.status + " · 已收到 " + lastSeq + " 个 token");
    if (data.done) { meta.textContent = `请求 ${rid} 完成，共 ${lastSeq} 个 token`; return; }
    if (data.failed) { setError("请求失败: " + rid); return; }
  }
}

document.getElementById("goBtn").onclick = async () => {
  const body = {
    prompt: document.getElementById("prompt").value,
    seed: Number(document.getElementById("seed").value),
    length: Number(document.getElementById("length").value),
  };
  if (!body.prompt.trim()) { setError("提示词不能为空"); return; }
  document.getElementById("output").textContent = "";
  setStatus("提交中…");
  const resp = await fetch("/api/generate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  if (!resp.ok) { setError("提交失败 HTTP " + resp.status); return; }
  const data = await resp.json();
  setStatus("已提交 " + data.request_id);
  streamRequest(data.request_id, 0);
};

document.getElementById("resumeBtn").onclick = () => {
  const rid = document.getElementById("rid").value.trim();
  const lastSeq = Number(document.getElementById("lastSeq").value || 0);
  if (!rid) { setError("请输入请求号"); return; }
  document.getElementById("output").textContent = "";
  setStatus("续读 " + rid);
  streamRequest(rid, lastSeq);
};

// ----------------------- 提交停滞看门狗 -----------------------
const WD_STATUS_TEXT = {
  disarmed: "未开启监控",
  watching: "监控中",
  triggered: "已触发（提交超时，现场已冻结）",
  not_triggered: "未触发（续写正常完成且未超时）",
};

function renderWatchdog(data) {
  const out = document.getElementById("wdOut");
  const lines = [];
  lines.push("状态：" + (WD_STATUS_TEXT[data.status] || data.status));
  if (data.request_id) {
    lines.push(`监控请求：${data.request_id}　落盘时限：${data.deadline_ms} ms`);
  }
  lines.push("当时已提交的最大序号：" + data.max_committed_seq);
  if (data.flushing_request) {
    lines.push("正在尝试保存生成进度的请求：" + data.flushing_request);
  } else if (data.status === "triggered") {
    lines.push("正在尝试保存生成进度的请求：无");
  }
  if (data.pending_tokens && data.pending_tokens.length) {
    lines.push("未提交 token：" + data.pending_tokens.map(
      p => `#${p.seq}(已等 ${p.waiting_ms} ms)`).join("，"));
  }
  const steps = (data.snapshot ? data.snapshot.recent_steps
                                : data.recent_steps) || [];
  if (steps.length) {
    lines.push("最近 " + steps.length + " 个解码步（token 序号 / 实际批大小）：");
    for (const s of steps) {
      lines.push(`  seq=${s.seq}  batch_size=${s.batch_size}`);
    }
  }
  if (data.snapshot) {
    const snap = data.snapshot;
    lines.push(`冻结时刻最久未提交：seq=${snap.oldest_uncommitted_seq}` +
               `，已等 ${snap.oldest_wait_ms} ms`);
  }
  if (data.saved_report) {
    lines.push("最近一份已保存现场：请求 " + data.saved_report.request_id +
               "（触发于 " +
               new Date(data.saved_report.triggered_at * 1000)
                 .toLocaleString() + "）");
  }
  out.textContent = lines.join("\\n");
}

async function refreshWatchdog() {
  const resp = await fetch("/api/watchdog");
  if (!resp.ok) { setError("看门狗查询失败 HTTP " + resp.status); return; }
  renderWatchdog(await resp.json());
}

document.getElementById("wdArmBtn").onclick = async () => {
  const rid = document.getElementById("wdRid").value.trim();
  const deadline_ms = Number(document.getElementById("wdDeadline").value);
  if (!rid) { setError("请输入正在生成的请求号"); return; }
  const resp = await fetch("/api/watchdog/arm", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({request_id: rid, deadline_ms}),
  });
  if (!resp.ok) {
    setError("开启监控失败 HTTP " + resp.status + " " +
             (await resp.text()));
    return;
  }
  renderWatchdog(await resp.json());
};

document.getElementById("wdRefreshBtn").onclick = refreshWatchdog;

document.getElementById("wdSaveBtn").onclick = async () => {
  const resp = await fetch("/api/watchdog/save", {method: "POST"});
  if (resp.status === 409) { setError("当前没有可保存的触发现场"); return; }
  if (!resp.ok) {
    setError("现场保存失败（上次报告仍可查，本次现场保留，可重试）HTTP " +
             resp.status);
    await refreshWatchdog();
    return;
  }
  setError("");
  await refreshWatchdog();
};

refreshWatchdog();
</script>
</body>
</html>
"""
