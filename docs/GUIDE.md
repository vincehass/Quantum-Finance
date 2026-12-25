# Working guide: architecture, modelling, math, metrics

This maps every idea to the file that implements it, so that you can edit it. Results are in [RESULTS.md](RESULTS.md), design tradeoffs in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Where things ran, and where they are

| What | Where |
|---|---|
| Code, tests, UI, six trained checkpoints | This repository |
| Training and backtests | A temporary cloud machine with 4 CPU cores and no GPU |
| Real-game dataset (five Parquet files, 1,598 games) | Not in Git. Rebuild it with `scripts/build_dataset.py`, or copy the files into `data/` |
| All other training runs | Not in Git. Retrain with the commands in section 9 |

Every circuit was **simulated**. Nothing ran on quantum hardware. Training uses a PyTorch statevector simulator. CUDA-Q runs QAOA, can sample the trained circuit (`scripts/run_inference.py --backend cudaq`), and checks the PyTorch simulator in `tests/test_quantum.py`.

The model is small on purpose: about 32,000 weights, of which 4,610 are the quantum prior.

## 2. The pipeline

```
data/polymarket_source.py ─► data/hub.py ─► data/features.py ─► model/world_model.py ─► model/inference.py
   public API                 state            windows             encoder, prior, predictor     256 joint futures
                                                                        │
                                                          quantum/statevector.py (training)
                                                          quantum/cudaq_backend.py (sampling)
                                                                        ▼
server/app.py ◄── engine.py ◄── trading/paper.py ◄── trading/strategy.py ◄── alloc/problem.py + alloc/solvers.py
   UI gateway       live loop      mock account          orders                 QUBO and solvers
```

`trading/strategy.py` is shared by the backtest and the live loop, so both make the same decisions from the same inputs.

## 3. Data and inputs

One example is a group of $M=4$ linked markets, seen for $W=16$ bars, with the next 16 bars as the target. Prices $p$ are handled as logits, $\ell=\log\frac{p}{1-p}$, because a move from 50 to 55 cents and one from 95 to 97 cents are then comparable.

Both windows use the same feature map, measured from the last observed logit (`features.view_features`):

- **Encoded:** eight two-bar averages of the logit path, plus mean spread, book imbalance and volume (11 numbers per market).
- **Known in advance, given straight to the prior and predictor:** price level, time to resolution, time to the next scheduled catalyst, category.

Three data sources share this format:

| Name | What it is | Used for |
|---|---|---|
| `lagged` | Simulated events where one or two markets react late | Checking that a real edge can be found |
| `null` | Simulated events, fairly priced | Checking that no edge is invented |
| `real` | Finished Polymarket games, five-minute bars | The test that matters |

Events are split in time order, no event is in two splits, and training events that overlap the validation period are dropped (`features.split_episodes`). Real data uses 70/15/15.

## 4. The model

**Encoder** (`WorldModel.encoder`). One MLP shared by all markets gives $h=f_\xi(x)\in\mathbb R^{32}$, 8 numbers per market. The target window goes through the same encoder: $t=f_\xi(y)$. This is the JEPA idea: predict the future's encoding, not its raw prices.

**Quantum prior** (`priors.QCBMPrior`). Futures are multimodal: a game breaks one way or the other. So the model draws a 12-bit latent action $z$, 3 bits per market, from a conditional Born machine. With context $c$, a small network outputs rotation angles, and

$$|\psi(c)\rangle = R_Y(\omega)\prod_{l=1}^{4} C_l\,R_Y(\phi_l(c))\,|0\rangle^{\otimes 12},\qquad \pi_\theta(z\mid c)=|\langle z|\psi(c)\rangle|^2 .$$

$C_l$ are CNOT layers: 1 and 3 link bits inside a market, 2 and 4 link neighbouring markets. That is 60 rotations and 20 CNOTs (`quantum/layout.py`). Removing the CNOTs gives the "product" baseline.

**Predictor** (`world_model.Predictor`). A residual network moves each market's state, reading only that market's own 3 bits:

$$\hat t^{(m)} = h^{(m)} + P_\psi\big(c,\;z^{(m)},\;m\big).$$

Given the context, any link between markets must therefore come from the prior. That makes entanglement testable.

**Readout** (`WorldModel.readout`). Trained afterwards, with everything else frozen, to turn a latent state into 16 future logits per market.

## 5. Training math

Code: `model/losses.py` and `model/trainer.py`.

**Energy score.** Draw $K$ codes, predict $\hat t_1,\dots,\hat t_K$, and compare them with the one future that happened:

$$\mathcal L_E=\frac1K\sum_k\rho(\hat t_k,t)-\frac{1}{2K(K-1)}\sum_{j\ne k}\rho(\hat t_j,\hat t_k),\qquad \rho(u,v)=\Big(\tfrac{\lVert u-v\rVert^2}{D}+\epsilon^2\Big)^{\beta/2}-\epsilon^\beta,\ \beta=\tfrac12 .$$

The first term pulls samples toward the truth. The second rewards spread, so the model cannot collapse to one average path. The target $t$ carries no gradient.

**Anti-collapse term (VISReg).** Without it, an encoder that outputs a constant would score perfectly. It is applied to $v\in\{h,\,t,\,t-h\}$:

$$R(v)=\operatorname{mean}(\mu_v^2)+10\,\operatorname{mean}\big((\sigma_v-1)^2\big)+\text{(sorted random projections against a Gaussian)}^2 .$$

Total: $\mathcal L=\mathcal L_E+\tfrac23\big[R(h)+R(t)+R(t-h)\big]$.

**Gradient for the circuit.** Sampling bits is not differentiable, so the prior learns from a score-function gradient with a leave-one-out cost:

$$C_k=\rho(\hat t_k,t)-\frac{1}{K-1}\sum_{j\ne k}\rho(\hat t_k,\hat t_j),\qquad \nabla_\theta\mathcal L_E\approx\frac{1}{K-1}\sum_k (C_k-\bar C)\,\nabla_\theta\log\pi_\theta(z_k\mid c).$$

On a simulator, $\log\pi_\theta$ comes from exact amplitudes and autograd. Hardware exposes only samples, so `--gradient shift` uses the parameter-shift rule instead:

$$\frac{\partial\mathcal L}{\partial\phi}=\tfrac12\Big(\mathbb E_{\phi+\pi/2}[C]-\mathbb E_{\phi-\pi/2}[C]\Big).$$

`tests/test_shift.py` checks the second against the first.

**Phases**

| Phase | What learns | Default |
|---|---|---|
| 1. Warm-up | Encoder, on $R$ only | 200 steps |
| 2. Joint | Encoder (slower), predictor, prior | Up to 2,500 steps in total, batch 256, 16 samples (64 for the prior) |
| 3. Readout | Readout only | 3,000 steps |
| 4. Calibration | One number, the edge trust (section 7) | On validation events |

Real games are scarce, so their training starts from the simulated-market checkpoint (`--init`) and runs 1,500 steps. Both choices were made on validation error.

## 6. Forecast metrics

Code: `model/evaluate.py`. All are measured on unseen events.

| Metric | Question it answers | Good |
|---|---|---|
| Energy score | How far are the sampled futures from what happened? The headline metric, in logits | Low, and below "no change" |
| Markets shuffled | The same samples with markets re-paired. Did the model learn links? | Clearly worse than the energy score |
| Joint direction, bits | How surprising was the up/down pattern of all four markets near a catalyst? | Below 4, which is four coin flips. Real games are at about 4.4 today |
| Correlation error | Do predicted links match realised ones? | Low |
| Drift correlation | Does the predicted average move match the real one? Needed to trade | Above 0 |
| Edge trust $\kappa$ | How much of a predicted move can be believed? | Above 0 |

On real games, "markets shuffled" is currently no worse than the energy score. **The model has not yet shown that it learned useful cross-market structure on real data.** That is the main modelling problem to solve.

## 7. From forecast to order

**Edge trust** (`evaluate.edge_shrinkage`). On validation events, regress realised moves $r$ on predicted moves $q$, with errors clustered by event because windows overlap:

$$b=\frac{\sum qr}{\sum q^2},\qquad \kappa=\operatorname{clip}(b-2\,\mathrm{se}(b),\,0,\,1),\qquad \text{fair}=\text{mid}+\kappa\,(\bar s-\text{mid}).$$

If the evidence is weak, $\kappa=0$, fair value equals the market price, and nothing trades.

**Position sizing** (`alloc/problem.py`). Up to four candidates $i$, each at 1, 2 or 4 tickets $s$, give 12 binary variables. With fair value $f_i$ and all-in cost per share $c_{is}$:

$$\min_x\; -\sum_{is} s\Big(\frac{f_i}{c_{is}}-1\Big)x_{is}+\frac{\lambda\tau}{2}\,x^\top\Sigma x,\qquad x_{is}x_{is'}=0 .$$

Here $\tau=1\%$ of equity is one ticket and $\lambda=2$ is half Kelly. $\Sigma$ is the payoff covariance: scenario covariance plus the uncertainty left until settlement.

**Solvers** (`alloc/solvers.py`):

- `exact` tries every portfolio. It is the default and always finds the optimum.
- `qaoa` alternates cost and mixer rotations in CUDA-Q, with a penalty for conflicting sizes.
- `qchop` starts in the worst valid portfolio and slowly rotates the objective, while an energy penalty keeps the state valid. The state ends near the best one.
- `greedy` and `random` are the baselines a quantum solver has to beat. At 12 bits none does.

`alloc/walks.py` adds a quantum stochastic walk for portfolio weights and a discrete quantum walk fitted to jump sizes.

**Execution** (`trading/paper.py`). Orders walk the displayed book and pay a fee of $\text{shares}\times\text{rate}\times p(1-p)$. Limits: 8% of equity per market, 20% per event, 60% in total. New positions stop at a 25% drawdown.

## 8. Trading metrics

Code: `trading/metrics.py`. Intervals resample whole events, not single trades, because trades on one game are not independent.

- **Brier gain:** $(\text{mid}-y)^2-(\text{fair}-y)^2$, averaged. Positive means better probabilities than the market. This is the most direct evidence of skill.
- **Profit with a 95% interval:** if the interval includes zero, the profit may be luck.
- **Maximum drawdown, calibration error, turnover, fees.**
- **Sharpe** is annualised from hourly returns. Over short tests it is very noisy, so do not use it to choose models.

## 9. Reproduce the experiments

```bash
# simulated markets
python scripts/train_qjepa.py --prior entangled-qcbm product-qcbm mixture-4 --seeds 0 1 2
python scripts/backtest_mock.py --runs runs --events 200 --prior entangled-qcbm mixture-4 oracle

# real games
for t in nba nhl nfl cfb ncaa-basketball; do python scripts/build_dataset.py --tag $t --games-only --events 900 --out data/$t.parquet; done
python scripts/train_qjepa.py --data data/*.parquet --name real --prior entangled-qcbm product-qcbm mixture-4 --seeds 0 1 2 --steps 1500 --init runs
python scripts/backtest_mock.py --data data/*.parquet --trained-on real --runs runs --prior entangled-qcbm product-qcbm mixture-4 --seeds 0 1 2

python scripts/make_report.py        # rewrites docs/RESULTS.md
```

A rebuilt dataset includes newer games, so its numbers will differ slightly.

## 10. What must change to scale

These are limits of the current code, in the order I would remove them.

| Limit today | Where | Change |
|---|---|---|
| Training runs on CPU only | `model/trainer.py`, `model/evaluate.py` | Add a `--device` option and move tensors to it. The simulator already follows its input's device in most places |
| Few real examples, no real order books | `scripts/record.py` | Run the recorder on an always-on machine, and add sports and seasons |
| The whole dataset is loaded into memory | `features.windows`, `store.load_episodes` | Stream windows from Parquet |
| Settings are command-line flags and runs are JSON files | `scripts/train_qjepa.py` | Config files and an experiment tracker |
| Exactly four markets per event | `ModelConfig.markets` | Overlapping groups of four, or a set encoder. Statevector cost doubles with each qubit: 12 qubits is 4,096 amplitudes, 24 is 16.8 million |
| Feed, model and API share one process | `server/app.py` | Split into a feed service, an inference worker and a gateway, joined by a message queue |
| Mock account lives in memory | `trading/paper.py` | Store orders and fills in a database |

Before adding qubits, make the current model learn real cross-market links (section 6). A larger circuit does not fix missing signal.
