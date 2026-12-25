#!/usr/bin/env python
"""Train one or more priors on the same data and write checkpoints + metrics.

  python scripts/train_qjepa.py --prior entangled-qcbm mixture-4 --seeds 0 1 2
  python scripts/train_qjepa.py --prior entangled-qcbm --gradient shift --steps 600
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from qpm.data.features import REAL_SPLIT, split_episodes, windows
from qpm.data.store import load_episodes
from qpm.data.synthetic import make_dataset
from qpm.model.evaluate import drift, edge_shrinkage, evaluate
from qpm.model.priors import PRIORS
from qpm.model.trainer import TrainConfig, config_dict, predict_paths, train_readout, train_world_model
from qpm.model.world_model import ModelConfig, WorldModel


def dataset(a):
    if a.data:
        return [e for f in a.data for e in load_episodes(f)]
    return make_dataset(a.episodes, seed=a.data_seed, efficiency=a.regime)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior", nargs="+", default=["entangled-qcbm", "mixture-4"], choices=PRIORS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--regime", choices=["lagged", "null"], default="lagged")
    p.add_argument("--episodes", type=int, default=6000)
    p.add_argument("--data-seed", type=int, default=11)
    p.add_argument("--data", nargs="+", help="episodes from build_dataset.py instead of synthetic ones")
    p.add_argument("--name", help="checkpoint prefix for --data")
    p.add_argument("--init", help="folder of checkpoints to start from, for example ones trained on synthetic markets")
    p.add_argument("--init-name", default="lagged", help="their prefix")
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--gradient", choices=["ideal", "shift"], default="ideal")
    p.add_argument("--shots", type=int, default=512)
    p.add_argument("--readout-flip", type=float, default=0.0)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--pair-weight", type=float, default=0.0)
    p.add_argument("--no-local-codes", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default="runs")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.data:
        a.regime = a.name or Path(a.data[0]).stem      # names the checkpoints after the dataset
    episodes = dataset(a)
    # Real data is scarce, so it uses the same 70/15/15 split as backtest_mock.py --data.
    # The backtest must never trade an event that trained or calibrated the model.
    tr, va, te = split_episodes(episodes, *(REAL_SPLIT if a.data else (0.85, 0.075)))
    wtr, wva, wte = windows(tr, a.stride), windows(va, a.stride), windows(te, a.stride)
    print(json.dumps({"episodes": [len(tr), len(va), len(te)], "windows": [len(wtr), len(wva), len(wte)]}), flush=True)
    for prior in a.prior:
        for seed in a.seeds:
            t0 = time.time()
            torch.manual_seed(seed)
            mc = ModelConfig(prior=prior, local_codes=not a.no_local_codes)
            tc = TrainConfig(steps=a.steps, batch=a.batch, seed=seed, gradient=a.gradient, shots=a.shots,
                             readout_flip=a.readout_flip, beta=a.beta, pair_weight=a.pair_weight)
            m = WorldModel(mc)
            if a.init:
                first = Path(a.init) / f"{a.init_name}_{prior}_s{seed}.pt"
                first = first if first.exists() else Path(a.init) / f"{a.init_name}_{prior}_s0.pt"
                m.load_state_dict(WorldModel.load(first)[0].state_dict())
            log = lambda s: print(s, flush=True)
            hist = train_world_model(m, wtr, tc, log)
            readout = train_readout(m, wtr, tc)
            cal = edge_shrinkage(*drift(predict_paths(m, wva), wva), wva.episode)
            m.edge_shrink.fill_(cal["shrink"])
            res = {"prior": prior, "seed": seed, "regime": a.regime, "gradient": a.gradient,
                   "test": evaluate(m, wte), "val": evaluate(m, wva), "calibration": cal, "readout_loss": readout,
                   "prior_params": sum(q.numel() for q in m.prior.parameters()) if m.prior else 0,
                   "seconds": time.time() - t0, "history": hist, "config": config_dict(mc, tc)}
            name = f"{a.regime}_{prior}{'_shift' if a.gradient == 'shift' else ''}_s{seed}"
            m.save(out / f"{name}.pt", regime=a.regime, source="polymarket" if a.data else "synthetic",
                   bar_seconds=episodes[0].dt, seed=seed,
                   categories=sorted({e.category for e in episodes}) if a.data else [], calibration=cal, test=res["test"])
            (out / f"{name}.json").write_text(json.dumps(res, indent=1))
            log(json.dumps({"done": name, "seconds": round(res["seconds"]), "val_energy": res["val"]["energy_score"], **res["test"], **cal}))


if __name__ == "__main__":
    main()
