#!/usr/bin/env python
"""Forecast one cluster: fair prices, joint odds, what-if slices, rebalance targets.

  python scripts/run_inference.py                              # synthetic event
  python scripts/run_inference.py --backend cudaq --samples 512
  python scripts/run_inference.py --live --tag fed             # public Polymarket data
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np

from qpm.data.hub import Hub
from qpm.data.replay_feed import ReplayFeed, synthetic_stream
from qpm.engine import Engine, ModelBank


def timed(fn, n=20):
    ms = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ms.append((time.perf_counter() - t) * 1000)
    return float(np.median(ms)), float(np.quantile(ms, .95))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior", default="entangled-qcbm")
    p.add_argument("--trained-on", help="checkpoint prefix; default: real with --live, else lagged")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--steps", type=int, help="recursive steps of 16 bars; default 3, or 1 with cudaq, "
                   "where every later step runs one circuit per scenario")
    p.add_argument("--backend", choices=["torch", "cudaq"], default="torch")
    p.add_argument("--readout-flip", type=float, default=0.0, help="simulated readout error per qubit")
    p.add_argument("--solver", default="qchop")
    p.add_argument("--if-market", type=int, default=0)
    p.add_argument("--live", action="store_true")
    p.add_argument("--tag")
    p.add_argument("--runs", default="checkpoints")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    a.steps = a.steps or (1 if a.backend == "cudaq" else 3)
    a.trained_on = a.trained_on or ("real" if a.live else "lagged")
    bank = ModelBank(a.runs, a.trained_on, a.seed)
    hub = Hub(bank.bar_seconds)
    if a.live:
        from qpm.data.polymarket_source import LiveFeed
        feed = LiveFeed(hub, max_events=5, tag=a.tag)

        async def load():
            await feed.start()
            await feed.client.close()
        asyncio.run(load())
    else:
        ReplayFeed(hub, synthetic_stream(5), warmup=90).prime()
    if a.prior not in bank.models:
        raise SystemExit(f"No checkpoint for {a.prior}. Run: python scripts/train_qjepa.py --prior {a.prior}")
    eng = Engine(hub, bank, K=a.samples, steps=a.steps)
    eng.set_model(a.prior)
    model = bank.models[a.prior]
    model.set_backend(a.backend, a.readout_flip)
    ready = [c for c in hub.clusters if hub.context(c)]
    if not ready:
        raise SystemExit("No event has four quoted markets and 16 bars of history yet.")
    eng.step()
    cid = ready[0]
    f = eng.latest[cid]
    wi = f.what_if(f.markets[a.if_market], "up")
    n = 3 if a.backend == "cudaq" else 20
    lat = {"one_horizon": timed(lambda: eng.forecast(cid, steps=1), n),
           f"{a.steps}_horizons": timed(lambda: eng.forecast(cid), 3)}
    t = time.perf_counter()
    pl = eng.propose([cid], solver=a.solver)
    lat["allocate"] = ((time.perf_counter() - t) * 1000,) * 2
    if a.json:
        print(json.dumps({"forecast": f.to_dict(), "what_if": wi, "plan": pl.to_dict(), "latency_ms": lat}))
        return
    c = hub.clusters[cid]
    print(f"{c.title}  [{c.source}]  model={a.prior}  backend={a.backend}  K={a.samples}\n")
    print(f"{'market':<20}{'mid':>7}{'fair':>7}{'raw':>7}{'P10':>7}{'P90':>7}{'P(up)':>7}   if {hub.metas[f.markets[a.if_market]].ticker} rises")
    q = np.quantile(f.view.scenarios, [.1, .9], axis=0)
    for i, r in enumerate(f.rows()):
        cond = f"{wi['after'][i]:.3f} ({wi['after'][i] - wi['before'][i]:+.3f} ± {2 * wi['se'][i]:.3f})" if wi["enough"] else "too few samples"
        print(f"{hub.metas[r['market_id']].ticker:<20}{f.mid[i]:>7.3f}{r['fair']:>7.3f}{r['raw']:>7.3f}{q[0][i]:>7.3f}{q[1][i]:>7.3f}{r['p_up']:>7.2f}   {cond}")
    j = f.joint()
    print("\nP(A and B) minus P(A)P(B), in points")
    for i, m in enumerate(f.markets):
        print(f"{hub.metas[m].ticker:<20}" + "".join(f"{100 * (j['joint'][i][k] - j['independent'][i][k]):>8.1f}" for k in range(4)))
    print(f"\nTrust in the model's edge (calibrated): {f.shrink:.2f}")
    d = pl.to_dict()
    if not d["rows"]:
        print("Rebalance: no candidate clears spread, fees and the minimum edge. Stay in cash.")
    for r in d["rows"]:
        print(f"Rebalance: {r['side']} {hub.metas[r['market_id']].ticker}  edge {r['edge'] * 100:.1f}c  tickets {r['tickets']}  walk weight {r['qsw_weight']:.2f}")
    for o in d["orders"]:
        print(f"  mock order: {o['action']} {o['side']} ${o['dollars']:.2f} at up to {o['limit']:.2f}")
    print("\nLatency, median / p95 ms: " + ", ".join(f"{k} {v[0]:.1f}/{v[1]:.1f}" for k, v in lat.items()))


if __name__ == "__main__":
    main()
