#!/usr/bin/env python
"""Automatic mock-money trading, on a replay or on live public prices.

  python scripts/paper_trader.py --bars 600                # fast synthetic replay
  python scripts/paper_trader.py --live --tag sports       # real prices, mock money

On live prices a checkpoint trained on synthetic data forecasts but does not
trade. Train on real history first (scripts/build_dataset.py).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from qpm.data.hub import Hub
from qpm.data.replay_feed import ReplayFeed, synthetic_stream
from qpm.engine import Engine, ModelBank
from qpm.trading.strategy import StrategyConfig


def line(eng: Engine) -> str:
    s = eng.acct.snapshot()
    return (f"equity ${s['equity']:,.2f}  cash ${s['cash']:,.2f}  realized {s['realized']:+,.2f}  positions {len(s['positions'])}"
            f"  fills {len(eng.acct.fills)}  drawdown {s['drawdown']:.1%}" + (f"  BREAKER: {s['breaker']}" if s["breaker"] else ""))


async def live(eng, a):
    from qpm.data.polymarket_source import LiveFeed
    from qpm.data.store import Recorder
    feed = LiveFeed(eng.hub, max_events=a.events, tag=a.tag, recorder=Recorder(a.store))
    await feed.start()
    if not any(eng.trust(n) for n in eng.bank.names):
        print("No checkpoint is calibrated on real markets, so this session watches and does not trade.")
    task = asyncio.create_task(feed.run())
    t = 0.0
    try:
        while not task.done():
            eng.step()
            if time.time() - t > 60:
                t = time.time(); print(time.strftime("%H:%M:%S"), line(eng), feed.hub.status["note"], flush=True)
            await asyncio.sleep(1)
        task.result()
    finally:
        task.cancel()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior", default="entangled-qcbm")
    p.add_argument("--trained-on", help="checkpoint prefix; default: real with --live, else lagged")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", default="checkpoints")
    p.add_argument("--solver", default="exact")
    p.add_argument("--cash", type=float, default=10_000)
    p.add_argument("--bars", type=int, default=600)
    p.add_argument("--regime", choices=["lagged", "null"], default="lagged")
    p.add_argument("--live", action="store_true")
    p.add_argument("--events", type=int, default=30)
    p.add_argument("--tag")
    p.add_argument("--store", default="data_store")
    p.add_argument("--out", default="runs/paper.json")
    a = p.parse_args()
    a.trained_on = a.trained_on or ("real" if a.live else "lagged")
    bank = ModelBank(a.runs, a.trained_on, a.seed)
    hub = Hub(bank.bar_seconds)
    feed = None
    if not a.live:
        feed = ReplayFeed(hub, synthetic_stream(21, a.regime)); feed.prime()
    eng = Engine(hub, bank, a.cash, StrategyConfig(solver=a.solver), steps=1, every=8)
    if not eng.bank.models:
        raise SystemExit("No checkpoints found. Run scripts/train_qjepa.py first.")
    eng.set_model(a.prior)
    eng.auto = True
    try:
        if a.live:
            asyncio.run(live(eng, a))
        else:
            for k in range(a.bars):
                feed.step(); eng.step()
                if (k + 1) % 100 == 0:
                    print(f"bar {k + 1:>5}  {line(eng)}", flush=True)
    except KeyboardInterrupt:
        pass
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"scorecard": eng.scorecard(), "fills": eng.acct.fills, "log": list(eng.log)}))
    f = eng.scorecard()["forecast"]
    if f:
        print(f"Brier model {f['brier_model']:.4f}  market {f['brier_market']:.4f}  over {f['events']} settled events")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
