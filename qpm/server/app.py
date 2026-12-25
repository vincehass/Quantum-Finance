"""Local gateway between the engine and the terminal UI. Mock money only."""
from __future__ import annotations

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..data.hub import Hub
from ..data.replay_feed import ReplayFeed, synthetic_stream
from ..engine import Engine, ModelBank
from ..quantum import cudaq_backend
from ..trading.execution import Order, PolymarketLiveAdapter

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "ui" / "dist"
LOCAL = {"localhost", "127.0.0.1", "[::1]"}


def _host(value: str) -> str:
    """Host part of an Origin or Host header."""
    h = value.split("://")[-1].split("/")[0]
    return h if h.endswith("]") else h.rsplit(":", 1)[0] if ":" in h else h


class OrderIn(BaseModel):
    market_id: str
    side: Literal["YES", "NO"] = "YES"
    action: Literal["BUY", "SELL"] = "BUY"
    kind: Literal["MARKET", "LIMIT"] = "MARKET"
    tif: Literal["GTC", "FOK", "FAK"] = "FAK"
    dollars: float = Field(0, ge=0, le=1e7, allow_inf_nan=False)
    shares: float = Field(0, ge=0, le=1e8, allow_inf_nan=False)
    limit: float | None = Field(None, gt=0, lt=1)
    post_only: bool = False
    tag: Literal["manual", "model"] = "manual"


class AllocIn(BaseModel):
    clusters: list[str] = []
    solver: Literal["exact", "greedy", "random", "qaoa", "qchop", "qsw"] = "qchop"
    risk_aversion: float = Field(2.0, ge=0.1, le=20)
    ticket_fraction: float = Field(0.01, ge=0.001, le=0.05)
    max_market_fraction: float = Field(0.08, ge=0.01, le=0.25)
    trust: float | None = Field(None, ge=0, le=1)


class WhatIfIn(BaseModel):
    cluster_id: str
    market: str
    direction: Literal["up", "down"]
    model: str | None = None


class SettingsIn(BaseModel):
    auto: bool | None = None
    model: str | None = None
    paused: bool | None = None
    speed: float | None = Field(None, ge=0.1, le=50)


class State:
    def __init__(self):
        env = os.environ.get
        self.hub = Hub()
        self.mode = env("QPM_FEED", "replay")
        self.regime = env("QPM_REGIME", "lagged")
        self.bank = ModelBank(env("QPM_RUNS", str(ROOT / "runs")), env("QPM_TRAINED_ON", "lagged"))
        self.feed = None
        self.recorder = None
        if self.mode == "live":
            from ..data.polymarket_source import LiveFeed
            from ..data.store import Recorder
            self.recorder = Recorder(env("QPM_STORE", str(ROOT / "data_store")))
            self.feed = LiveFeed(self.hub, max_events=int(env("QPM_EVENTS", "30")), tag=env("QPM_TAG"), recorder=self.recorder)
        elif self.mode == "replay":
            self.feed = ReplayFeed(self.hub, synthetic_stream(int(env("QPM_SEED", "7")), self.regime),
                                   speed=float(env("QPM_SPEED", "0.5")))
            self.feed.prime()
        else:
            raise SystemExit("QPM_FEED must be replay or live")
        self.engine = Engine(self.hub, self.bank, float(env("QPM_CASH", "10000")))
        self.engine.note(f"Feed: {self.hub.status['feed']}. Mock money only.")
        self.clients: dict[WebSocket, dict] = {}
        self.pool = ThreadPoolExecutor(1)          # solvers and CUDA-Q run one at a time, off the event loop


S: State = None  # type: ignore[assignment]


async def supervise(name: str, fn):
    """Restart a background job if it raises, and say so on screen."""
    while True:
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except Exception as exc:                   # noqa: BLE001
            S.engine.note(f"{name} failed: {type(exc).__name__}: {exc}"[:200], "error")
            S.hub.status.update(connected=False, note=f"{name}: {type(exc).__name__}: {exc}"[:160])
            await asyncio.sleep(10)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global S
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    S = State()
    jobs = [asyncio.create_task(supervise("Feed", S.feed.run)), asyncio.create_task(supervise("Engine", engine_loop)),
            asyncio.create_task(supervise("Push", push_loop))]
    yield
    for j in jobs:
        j.cancel()
    await asyncio.gather(*jobs, return_exceptions=True)
    if S.recorder:
        S.recorder.flush()
    S.pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="QPM gateway", lifespan=lifespan)


@app.middleware("http")
async def local_only(req: Request, call_next):
    """Refuse other websites and rebound DNS names: there is no login here."""
    origin = req.headers.get("origin")
    if _host(req.headers.get("host", "")) not in LOCAL or (origin and _host(origin) not in LOCAL):
        return JSONResponse({"detail": "This gateway only answers the local terminal."}, 403)
    return await call_next(req)


# ------------------------------------------------------------------- loops
async def engine_loop():
    while True:
        fresh = S.engine.step(limit=1)
        if fresh:
            await broadcast({"type": "forecast", "clusters": fresh})
        await asyncio.sleep(0.1)


def quote(mid: str) -> list:
    b = S.hub.books[mid]
    top = lambda lv: lv[0] if lv else (None, 0)
    m = b.mid
    return [None if m is None else round(m, 4), top(b.bids)[0], top(b.bids)[1], top(b.asks)[0], top(b.asks)[1],
            b.last_trade, round(b.imbalance(), 3), b.ts]


def ladder(mid: str) -> dict | None:
    b = S.hub.books.get(mid)
    if b is None:
        return None
    n = b.no_side()
    return {"market_id": mid, "ts": b.ts, "last": b.last_trade, "imbalance": b.imbalance(),
            "bids": b.bids[:15], "asks": b.asks[:15], "no_bids": n.bids[:15], "no_asks": n.asks[:15]}


def status() -> dict:
    e, h = S.engine, S.hub
    ms = sorted(e.infer_ms)
    return {**h.status, "clock": h.clock(), "mode": S.mode, "regime": S.regime if S.mode == "replay" else None,
            "auto": e.auto, "model": e.active, "models": e.bank.names,
            "backend": "torch statevector", "cudaq": cudaq_backend.target_name() if cudaq_backend.available() else None,
            "infer_ms": round(ms[len(ms) // 2], 1) if ms else None, "paused": getattr(S.feed, "paused", False),
            "speed": getattr(S.feed, "speed", None), "trust": e.trust(e.active) if e.active else 0.0,
            "live_enabled": False}


async def send(ws: WebSocket, msg: dict):
    try:
        await asyncio.wait_for(ws.send_text(json.dumps(msg)), 2)
    except Exception:                              # noqa: BLE001 - a dead or stuck client is dropped
        S.clients.pop(ws, None)


async def broadcast(msg: dict):
    if S.clients:
        await asyncio.gather(*(send(w, msg) for w in list(S.clients)))


async def push_loop():
    ver, seen, k = -1, 0.0, 0
    while True:
        await asyncio.sleep(0.25)
        k += 1
        h = S.hub
        if h.version != ver:
            ver = h.version
            await broadcast({"type": "catalogue", **catalogue()})
        dirty, h.dirty = h.dirty, set()
        fresh = [t for t in h.trades if t["ts"] >= seen][-60:]
        seen = max((t["ts"] for t in fresh), default=seen) + 1e-6
        msg = {"type": "tick", "q": {m: quote(m) for m in dirty if m in h.books}, "trades": fresh}
        for ws, want in list(S.clients.items()):
            extra = {"books": [b for m in want["watch"] if m in dirty and (b := ladder(m))]}
            await send(ws, msg | extra)
        if k % 4 == 0:
            await broadcast({"type": "status", "status": status(), "account": S.engine.acct.snapshot(),
                             "log": list(S.engine.log)[-40:]})


def catalogue() -> dict:
    h = S.hub
    return {"clusters": [c.__dict__ | {"forecastable": c.forecastable} for c in h.clusters.values()],
            "metas": [h.metas[m].to_dict() for c in h.clusters.values() for m in c.markets]}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    origin = sock.headers.get("origin", "")
    if _host(sock.headers.get("host", "")) not in LOCAL or (origin and _host(origin) not in LOCAL):
        await sock.close(1008)
        return
    await sock.accept()
    h = S.hub
    await sock.send_text(json.dumps({"type": "catalogue", **catalogue()}))
    await sock.send_text(json.dumps({"type": "tick", "q": {m: quote(m) for m in h.books}, "trades": list(h.trades)[-200:], "books": []}))
    await sock.send_text(json.dumps({"type": "status", "status": status(), "account": S.engine.acct.snapshot(),
                                     "log": list(S.engine.log)[-40:]}))
    await sock.send_text(json.dumps({"type": "forecast", "clusters": list(S.engine.latest)}))
    S.clients[sock] = {"watch": []}
    try:
        while True:
            m = json.loads(await sock.receive_text())
            if m.get("op") == "watch":
                ids = [x for x in m.get("markets", [])[:12] if x in h.metas]
                S.clients[sock]["watch"] = ids
                await send(sock, {"type": "tick", "q": {}, "trades": [], "books": [b for x in ids if (b := ladder(x))]})
            elif m.get("op") == "ping":
                await send(sock, {"type": "pong", "t": m.get("t")})
    except (WebSocketDisconnect, ValueError, RuntimeError):
        pass
    finally:
        S.clients.pop(sock, None)


# --------------------------------------------------------------------- REST
async def off_loop(fn, *a, **kw):
    return await asyncio.get_running_loop().run_in_executor(S.pool, lambda: fn(*a, **kw))


@app.get("/api/signals")
async def signals():
    """One row per market with a forecast, for the scanner."""
    return {"rows": [r | {"cluster_id": f.cluster_id, "ts": f.ts} for f in S.engine.latest.values() for r in f.rows()]}


def _forecast(cid: str, model: str | None):
    f = S.engine.latest.get(cid) if model in (None, S.engine.active) else S.engine.forecast(cid, model)
    if f is None:
        c = S.hub.clusters.get(cid)
        if c is None:
            raise HTTPException(404, "Unknown event")
        raise HTTPException(409, "This event has fewer than four quoted markets, so the model skips it." if not c.forecastable
                            else "Waiting for 16 bars of history.")
    return f


@app.get("/api/forecast/{cid}")
async def get_forecast(cid: str, model: str | None = None):
    f = _forecast(cid, model)
    return f.to_dict() | {"history": S.hub.history(cid), "joint": f.joint(), "bar_seconds": S.hub.bar_seconds,
                          "catalysts": S.hub.clusters[cid].catalysts}


@app.post("/api/whatif")
async def whatif(q: WhatIfIn):
    f = _forecast(q.cluster_id, q.model)
    try:
        return f.what_if(q.market, q.direction)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/tail/{cid}/{market}")
async def tail(cid: str, market: str):
    r = await off_loop(S.engine.tail, cid, market)
    if r is None:
        raise HTTPException(409, "No forecast for this market yet.")
    return r


@app.post("/api/alloc")
async def alloc(q: AllocIn):
    kw = q.model_dump()
    if not S.engine.latest:
        raise HTTPException(409, "No forecasts yet.")
    try:
        p = await off_loop(S.engine.propose, **kw)
    except cudaq_backend.CudaqUnavailable as exc:
        raise HTTPException(409, str(exc)) from exc
    return p.to_dict() | {"equity": S.engine.acct.equity(), "ticket": q.ticket_fraction * S.engine.acct.equity()}


def _submit(o: OrderIn) -> dict:
    if o.market_id not in S.hub.metas:
        raise HTTPException(404, "Unknown market")
    r = S.engine.acct.submit(Order(**o.model_dump()))
    S.engine._log_order(r)
    return r.to_dict()


@app.post("/api/orders")
async def submit(o: OrderIn):
    return _submit(o)


@app.post("/api/basket")
async def basket(orders: list[OrderIn]):
    if len(orders) > 50:
        raise HTTPException(400, "At most 50 orders per basket")
    return {"orders": [_submit(o) for o in orders]}


@app.delete("/api/orders/{order_id}")
async def cancel(order_id: str):
    return {"cancelled": S.engine.acct.cancel(order_id)}


@app.post("/api/cancel_all")
async def cancel_all():
    n = S.engine.acct.cancel_all()
    S.engine.note(f"Cancelled {n} open orders", "warn")
    return {"cancelled": n}


@app.post("/api/kill")
async def kill():
    S.engine.auto = False
    n = S.engine.acct.kill()
    S.engine.note(f"KILL SWITCH: cancelled {n} orders, AUTO off, new buys blocked", "error")
    return {"cancelled": n, "killed": True}


@app.post("/api/rearm")
async def rearm():
    S.engine.acct.rearm()
    S.engine.note("Kill switch released", "warn")
    return {"killed": False}


@app.post("/api/settings")
async def settings(q: SettingsIn):
    e = S.engine
    if q.model:
        try:
            e.set_model(q.model)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    if q.auto is not None:
        if q.auto and e.acct.killed:
            raise HTTPException(409, "Release the kill switch first.")
        e.auto = q.auto
        e.note(f"AUTO mock trading {'on' if q.auto else 'off'}", "warn")
    for k in ("paused", "speed"):
        if getattr(q, k) is not None:
            if S.mode != "replay":
                raise HTTPException(409, "Only a replay can be paused or sped up.")
            setattr(S.feed, k, getattr(q, k))
    return status()


@app.get("/api/portfolio")
async def portfolio():
    a = S.engine.acct
    step = max(1, len(a.equity_curve) // 600)
    return {"snapshot": a.snapshot(), "fills": a.fills[-200:], "closed": a.closed[-200:],
            "equity": a.equity_curve[::step] + a.equity_curve[-1:], "scorecard": S.engine.scorecard()}


@app.get("/api/benchmark")
async def benchmark():
    f = ROOT / "docs" / "benchmark.json"
    if not f.exists():
        raise HTTPException(404, "Run scripts/make_report.py first.")
    return json.loads(f.read_text())


@app.post("/api/live")
async def live():
    """There is no path from here to a real order."""
    raise HTTPException(403, f"Live trading is off. Credentials configured: {PolymarketLiveAdapter.credentials_present()}. "
                             "It needs mock-money results you have reviewed, your approval, and code that does not exist yet.")


if UI.exists():
    app.mount("/", StaticFiles(directory=UI, html=True), name="ui")


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("QPM_PORT", "8000")), log_level="warning")


if __name__ == "__main__":
    main()
