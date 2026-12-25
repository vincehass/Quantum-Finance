# Architecture and tradeoffs

```
Polymarket public API ─┐                          ┌─ scan, book, scenario and correlation panels
  (polymarket-client)  ├─► Hub ─► WorldModel ─► View ─► QUBO ─► orders ─► MockPaperAdapter ─► account
synthetic / replay ────┘   │      (JEPA + QCBM)   │   (QAOA, Q-CHOP,  │     (book walk, fees, limits)
                           └─► Recorder (Parquet) │    QSW, exact)    └─ PolymarketLiveAdapter: refuses
                                                  └─ edge trust from held-out events
```

| Folder | Contents |
|---|---|
| `qpm/data` | Market records, Polymarket connector, recorder, synthetic markets, features |
| `qpm/quantum` | Circuit layout, differentiable simulator, CUDA-Q backend |
| `qpm/model` | Encoder, priors, predictor, losses, training, evaluation, inference |
| `qpm/alloc` | QUBO, solvers, quantum walks |
| `qpm/trading` | Execution interface, mock account, strategy, backtest, metrics |
| `qpm/server`, `ui` | Local gateway and React terminal |

## Model

One event is a cluster of four linked markets. A shared encoder maps each market's last 16 bars to 8 numbers. The prior draws a 12-bit latent action, 3 bits per market, from a 12-qubit, 4-layer circuit: 60 RY rotations and 20 CNOTs, the paper's layout. The predictor turns context plus code into the next latent state. Each market sees only its own 3 bits by default, so any link between markets has to come from the prior. A readout, trained afterwards with everything else frozen, decodes the latent state to prices.

Loss: energy score plus VISReg on the context, the target and their difference. Encoder first, then predictor and prior together.

Scheduled events are given directly to the prior and predictor. Without that, the encoder dropped them and the model learned no correlation at all.

## Decisions and tradeoffs

**Ideal or finite-shot gradients.** Training uses exact Born probabilities from a simulator, which costs one state per observation. Parameter shift, the only option on hardware, needs two circuits for each of 60 angles: at 512 shots and a batch of 256 that is about 15.7 million shots per step. The shift path here samples 8 observations and 12 angles per step (about 98,000 shots) and matches the exact gradient in a test. Use it to study hardware cost, not to train the main model.

**Qubit count.** Three bits per market gives 12 qubits for four markets and 4,096 amplitudes. Eight markets would need 24 qubits and 16.8 million amplitudes per observation, which is out of reach for this batch size on a CPU and heavy on a GPU. Larger events are better split into overlapping groups of four.

**Scarce history.** On synthetic markets, 400 events overfit and about 4,000 were needed before correlations were learned. Five leagues give about 1,600 usable finished games. So training starts from a synthetic checkpoint and continues on real games (`--init`), which lowered validation error against training from scratch. Past order books are not public, so start the recorder now.

**Which side is YES.** Polymarket lists a spread for the favourite, who may be either team. Taken as listed, moneyline and spread correlate at -0.11 on average in NBA games. Quoted from the moneyline team's side, they correlate at +0.85. The connector swaps the two tokens where needed, so the model sees one consistent sign.

**Latency.** See `scripts/run_inference.py` for figures on your machine. On a 4-core CPU, one 16-bar forecast with 256 scenarios takes about 10 ms and three recursive horizons about 400 ms. Prices move faster than a CPU Q-CHOP solve (about 2.5 s), so the allocator suits minutes, not milliseconds.

**Does quantum help sizing?** Not at this size. Twelve bits can be checked exhaustively in under a millisecond, and greedy search and random sampling also found the optimum on the test problems. The solvers are here to be measured. `exact` is the default for backtests.

**Allocation constraint.** Each pick takes 0, 1, 2 or 4 tickets. A "choose exactly k" budget would leave valid portfolios two bit flips apart, and Q-CHOP then stays in cash. Bankroll caps are applied when orders are cut.

**Q-CHOP source.** NVIDIA's notebook says its Q-CHOP code is proprietary. This version is written from the paper (arXiv:2403.05653), and the quantum stochastic walk from arXiv:2507.03963.

## Additions to the brief

- **Edge trust.** On held-out events, realised moves are regressed on predicted ones, and only the lower confidence bound is traded. A model with no edge stays in cash.
- **A market with nothing to find.** `null` markets are priced efficiently. A strategy that profits there is broken.
- **An oracle.** It knows the simulator's true odds. It profits on `lagged` markets and does not trade on `null` ones, which validates the engine.
- **Market shuffle.** Breaking the link between markets shows how much joint structure a prior learned.
- **Synthetic models cannot trade live prices.** Their trust is forced to zero there.
- **Graduation checks**, shown in PORT > SCORECARD: 200 settled events, a Brier gain and mock PnL whose 95% intervals exclude zero, drawdown under 20%, calibration error under 5 points. Synthetic runs never pass.

## Data notes

- The connector uses `polymarket-client` 0.24. Protocol v2 markets trade `positionId`, v1 markets trade `clobTokenId`. It asks for both, because the SDK lists only v1 by default.
- Fees come from each market's own `feeSchedule`. Polymarket's two fee pages disagree on politics and economics, so the fallback is the higher rate, 5%.
- The SDK handles the 10-second ping. It reports rate-limit warnings only on order responses, so that light stays "OK" until live trading exists.

## Roadmap

1. **Done:** data layer, model, allocator, mock engine, terminal, first comparison on finished games.
2. **Next:** record live books, then retrain and rerun the comparison with real spreads and depth.
3. **Then:** paper trade live prices until the graduation checks have enough settled events.
4. **On hold until you approve it:** live execution. It needs a geoblock check, vault credentials, order signing through the SDK, and fill and settlement reconciliation.
