# Quantum-Finance

Quantum-Finance based on JEPA is explicitly built to learn multimodal, correlated future distributions by sampling n n-bit binary latent actions from a conditional Quantum Circuit Born Machine (QCBM) and training via a sampled energy score plus VISReg regularization.

## QPM terminal for prediction markets

Forecasts groups of linked Polymarket markets with a small quantum prior, sizes positions with QAOA, Q-CHOP or an exact solver, and trades **mock money** in a Bloomberg-style terminal.

**It cannot place a real order.** There is no wallet code, no key is read, and the live adapter refuses every call.

Read [docs/RESULTS.md](docs/RESULTS.md) before trusting any forecast. In short: the forecasts clearly beat assuming that prices stay put, but no model has shown a trading edge. On simulated markets entanglement helps the quantum prior, and a small classical mixture still beats it. On about 1,600 finished games the priors tie, and mock profit cannot be told apart from zero.

## Run it

Needs Python 3.11+ and Node 22+. CUDA-Q installs from PyPI on Linux and Apple silicon. Without it everything runs except QAOA and the CUDA-Q sampling backend.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
npm --prefix ui ci && npm --prefix ui run build
python -m qpm.server.app            # open http://localhost:8000
```

That starts a synthetic replay using the checkpoints in `checkpoints/`. For real public prices with mock money:

```bash
QPM_FEED=live QPM_TAG=sports python -m qpm.server.app
```

That uses the checkpoints trained on finished games. They may trade mock money on sports only. A model trained on synthetic data, or on another kind of market, forecasts live prices but is not allowed to trade on them.

| Variable | Default | Meaning |
|---|---|---|
| `QPM_FEED` | `replay` | `replay` or `live` |
| `QPM_TAG`, `QPM_EVENTS` | none, `30` | Which live events to follow, and how many |
| `QPM_REGIME` | `lagged` | Replay with a planted edge, or `null` for none |
| `QPM_SPEED` | `0.5` | Replay bars per second |
| `QPM_CASH` | `10000` | Mock bankroll |
| `QPM_RUNS`, `QPM_TRAINED_ON` | `checkpoints`; `lagged`, or `real` when live | Checkpoint folder and prefix |
| `QPM_CUDAQ_TARGET` | CPU | For example `nvidia` on a GPU machine |

## Scripts

| Script | What it does |
|---|---|
| `scripts/train_qjepa.py` | Train any prior: ideal gradients, or finite-shot parameter shift with `--gradient shift` |
| `scripts/run_inference.py` | One event: fair prices, joint odds, what-if, rebalance, latency. `--backend cudaq` samples the circuit in CUDA-Q |
| `scripts/backtest_mock.py` | Mock-money backtest on unseen events, with an oracle check and a no-edge control |
| `scripts/paper_trader.py` | Automatic mock trading, replay or `--live` |
| `scripts/record.py` | Record live books, trades, scores and resolutions to Parquet |
| `scripts/build_dataset.py` | Build a training set from resolved Polymarket events |
| `scripts/make_report.py` | Rebuild `docs/RESULTS.md` |

## Train on real markets

```bash
for t in nba nhl nfl cfb ncaa-basketball; do python scripts/build_dataset.py --tag $t --games-only --events 900 --out data/$t.parquet; done
python scripts/train_qjepa.py --data data/*.parquet --name real --prior entangled-qcbm mixture-4 --steps 1500 --init checkpoints
python scripts/backtest_mock.py --data data/*.parquet --trained-on real --runs runs --prior entangled-qcbm mixture-4
QPM_FEED=live QPM_RUNS=runs python -m qpm.server.app
```

Polymarket keeps five-minute price history for months but one-minute history for only about two weeks, so real datasets use five-minute bars. Past order books are not public, so they assume a 2-cent spread. Leave `scripts/record.py` running to collect real ones. Markets are picked by final volume, which is a mild look-ahead in the choice of markets, not in prices.

## Tests

`pytest` covers the simulator against CUDA-Q, the parameter-shift gradient against the exact one, solvers against brute force, cash conservation, look-ahead, the oracle and no-edge controls, the live connector against the SDK's own types, and the gateway's refusals.

The model, the math, the metrics and what to change to scale: [docs/GUIDE.md](docs/GUIDE.md). Design tradeoffs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
