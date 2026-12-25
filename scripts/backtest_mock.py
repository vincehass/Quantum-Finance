#!/usr/bin/env python
"""Mock-money backtest of trained checkpoints on events none of them has seen.

  python scripts/backtest_mock.py --prior entangled-qcbm mixture-4 oracle
  python scripts/backtest_mock.py --regime null --prior entangled-qcbm      # control: should not make money
  python scripts/backtest_mock.py --data data/sports.parquet --prior mixture-4

`oracle` knows the simulator's true probability. It checks the engine and shows
the most any model could earn. It is not a strategy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qpm.alloc.solvers import SOLVERS
from qpm.data.features import REAL_SPLIT, split_episodes
from qpm.data.store import load_episodes
from qpm.data.synthetic import make_dataset
from qpm.model.world_model import WorldModel
from qpm.trading.backtest import ModelForecaster, OracleForecaster, run_backtest
from qpm.trading.strategy import StrategyConfig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior", nargs="+", default=["entangled-qcbm", "mixture-4", "oracle"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--regime", default="lagged", help="synthetic regime of the test events: lagged or null")
    p.add_argument("--trained-on", default="lagged", help="checkpoint prefix")
    p.add_argument("--data", nargs="+", help="episodes from build_dataset.py; only the last 15%% is traded")
    p.add_argument("--events", type=int, default=300)
    p.add_argument("--data-seed", type=int, default=2024)
    p.add_argument("--solver", default="exact", choices=[*SOLVERS, "qsw"])
    p.add_argument("--cash", type=float, default=10_000)
    p.add_argument("--shrink", type=float, help="override the calibrated trust in the model's edge")
    p.add_argument("--runs", default="checkpoints")
    p.add_argument("--out", default="runs/backtests")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.data:
        a.regime = "real"
        eps = split_episodes([e for f in a.data for e in load_episodes(f)], *REAL_SPLIT)[2]
    else:
        eps = make_dataset(a.events, seed=a.data_seed, efficiency=a.regime)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'model':<24}{'PnL $':>10}{'95% interval':>22}{'Sharpe':>8}{'maxDD':>7}{'trades':>8}"
          f"{'Brier gain x1e4 [95%]':>28}{'ECE':>7}", flush=True)
    for prior in a.prior:
        for seed in ([0] if prior == "oracle" else a.seeds):
            if prior == "oracle":
                if a.data:
                    raise SystemExit("The oracle only exists for synthetic events.")
                fc = OracleForecaster()
            else:
                f = Path(a.runs) / f"{a.trained_on}_{prior}_s{seed}.pt"
                if not f.exists():
                    raise SystemExit(f"{f} is missing. Train it with scripts/train_qjepa.py --prior {prior}")
                fc = ModelForecaster(WorldModel.load(f)[0], shrink=a.shrink)
            torch.manual_seed(seed)
            r = run_backtest(eps, fc, StrategyConfig(solver=a.solver), a.cash)
            r |= {"prior": prior, "seed": seed, "regime": a.regime, "trained_on": a.trained_on,
                  "solver_name": a.solver, "shrink": getattr(fc, "shrink", 1.0)}
            r.pop("fills")
            tag = "" if a.shrink is None else f"_trust{a.shrink:g}"
            (out / f"{a.regime}_{prior}_s{seed}_{a.solver}{tag}.json").write_text(json.dumps(r))
            c, g = r["account"], r["forecast"]
            lo, hi = c["pnl_ci"]
            ci = "[" + ", ".join(f"{x * 1e4:+.1f}" for x in g["brier_gain_ci"]) + "]"
            print(f"{prior + ' s' + str(seed):<24}{c['pnl']:>10,.0f}{f'[{lo:,.0f}, {hi:,.0f}]':>22}{c['sharpe']:>8.2f}"
                  f"{c['max_drawdown']:>7.1%}{c['trades']:>8}{g['brier_gain'] * 1e4:>+9.2f} {ci:>18}{g['ece_model']:>7.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
