"""Staged training from Appendix A.3, plus the frozen readout and evaluation."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from ..data.features import SCALE, WindowSet
from .losses import energy_terms, pair_energy_terms, rho, visreg
from .priors import QCBMPrior
from .world_model import ModelConfig, WorldModel


@dataclass
class TrainConfig:
    steps: int = 2500
    batch: int = 256
    K: int = 16
    K_prior: int = 64           # extra draws for the prior's score-function update
    warm_encoder: int = 200     # representation loss only
    warm_prior: int = 200       # then predictor and prior learn together
    lr_encoder: float = 3e-4
    lr_encoder_late: float = 1e-4
    lr: float = 1e-3
    lr_prior: float = 5e-3
    pair_weight: float = 0.0    # weight on two-market energy scores
    near_fraction: float = 0.5  # share of each batch with a scheduled catalyst ahead
    lam_reg: float = 2 / 3      # weight on each of R(h), R(t), R(t - h)
    beta: float = 0.5
    readout_steps: int = 3000
    readout_lr: float = 2e-3
    seed: int = 0
    gradient: str = "ideal"     # or "shift": finite-shot parameter shift
    shots: int = 512
    shift_obs: int = 8
    shift_coords: int = 12
    readout_flip: float = 0.0
    log_every: int = 250


def parameter_shift_step(prior: QCBMPrior, h, target, predict, K, tc: TrainConfig):
    """Finite-shot estimate of Eq. (14), backpropagated into the conditioner.

    Uses only measured bit strings. Observations and coordinates are
    subsampled with inverse-probability weights.
    """
    B, L, n = h.shape[0], prior.layout.layers, prior.n
    b, G = min(tc.shift_obs, B), n * (L + 1)
    r = min(tc.shift_coords, G)
    obs = torch.randperm(B)[:b]
    coords = torch.randperm(G)[:r]
    angles = prior.angles(h[obs])                               # (b, L, n), has grad
    body = angles.detach()
    term = prior.terminal.detach().expand(b, -1)
    with torch.no_grad():
        ref = predict(h[obs], prior.sample_from_angles(body, term, K))
        def cost(bd, tm):
            z = prior.sample_from_angles(bd, tm, tc.shots)
            # Evaluate each distinct code once; shots repeat codes heavily.
            total = torch.zeros(b)
            for i in range(b):
                u, c = torch.unique(z[i], dim=0, return_counts=True)
                p = predict(h[obs[i]][None], u[None])[0]
                C = rho(p, target[obs[i]][None], tc.beta) - rho(p[:, None], ref[i][None], tc.beta).mean(1)
                total[i] = (C * c).sum() / c.sum()
            return total
        g_body, g_term = torch.zeros_like(body), torch.zeros_like(term)
        for j in coords.tolist():
            l, q = divmod(j, n)
            vals = []
            for sign in (1, -1):
                bd, tm = body.clone(), term.clone()
                (bd[:, l] if l < L else tm)[:, q] += sign * math.pi / 2
                vals.append(cost(bd, tm))
            g = 0.5 * (vals[0] - vals[1])
            (g_body[:, l] if l < L else g_term)[:, q] = g
    scale = (G / r) / b      # (G/r) * (B/b) * (1/B)
    angles.backward(g_body * scale)
    prior.terminal.grad = (0 if prior.terminal.grad is None else prior.terminal.grad) + g_term.sum(0) * scale


def train_world_model(model: WorldModel, data: WindowSet, tc: TrainConfig, log=print) -> list[dict]:
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    x, y = torch.from_numpy(data.x), torch.from_numpy(data.y)
    near, far = np.flatnonzero(data.near), np.flatnonzero(~data.near)
    enc, pred = list(model.encoder.parameters()), list(model.predictor.parameters())
    pri = [p for p in model.prior.parameters() if p.requires_grad] if model.prior is not None else []
    groups = [{"params": enc, "lr": tc.lr_encoder}, {"params": pred, "lr": tc.lr}]
    if pri:
        groups.append({"params": pri, "lr": tc.lr_prior})
    opt = torch.optim.AdamW(groups, weight_decay=1e-5)
    if isinstance(model.prior, QCBMPrior):
        model.prior.readout_flip = tc.readout_flip
    det, hist, t0 = model.prior is None, [], time.time()
    for it in range(tc.steps):
        # Stratifying on an observed input leaves p(future | observation) intact.
        k = int(tc.batch * tc.near_fraction) if len(near) and len(far) else 0
        idx = np.concatenate([rng.choice(near, k), rng.choice(far if k else len(data), tc.batch - k)])
        idx = torch.from_numpy(idx)
        c, t = model.context(x[idx]), model.encode(y[idx])
        h = c[:, :model.cfg.d]
        shape = min(1.0, it / 100)
        reg = tc.lam_reg * sum(visreg(v, shape) for v in (h, t, t - h))
        loss, energy = reg, torch.zeros(())
        opt.zero_grad(set_to_none=True)
        if it >= tc.warm_encoder:
            opt.param_groups[0]["lr"] = tc.lr_encoder_late
            K = 2 if det else tc.K
            learn = bool(pri) and it >= tc.warm_prior
            shift = learn and tc.gradient == "shift" and isinstance(model.prior, QCBMPrior)
            if learn and not shift:
                zp, logp = model.prior.sample_log_prob(c.detach(), tc.K_prior)
                z = zp[:, :K]
            else:
                z = model.sample_codes(c, K)
            p = model.predictor(c, z)
            target = t.detach()
            if det:
                energy = (p[:, 0] - target).square().mean()
            else:
                e, _ = energy_terms(p, target, tc.beta)
                if tc.pair_weight > 0:
                    e = e + tc.pair_weight * pair_energy_terms(p, target, model.cfg.markets, tc.beta)[0]
                energy = e.mean()
            loss = loss + energy
            if shift:
                parameter_shift_step(model.prior, c.detach(), target, model.predictor, tc.K, tc)
            elif learn:
                with torch.no_grad():
                    q = model.predictor(c, zp)
                    _, cost = energy_terms(q, target, tc.beta)
                    if tc.pair_weight > 0:
                        cost = cost + tc.pair_weight * pair_energy_terms(q, target, model.cfg.markets, tc.beta)[1]
                # Centring the cost per observation leaves the expected
                # gradient unchanged and lowers its variance.
                adv = cost - cost.mean(1, keepdim=True)
                loss = loss + (logp * adv).sum(1).mean() / (tc.K_prior - 1)
        loss.backward()
        for g in (enc, pred, pri):
            if g:
                torch.nn.utils.clip_grad_norm_(g, 5.0)
        opt.step()
        if it % tc.log_every == 0 or it == tc.steps - 1:
            hist.append({"step": it, "energy": float(energy.detach()), "reg": float(reg.detach()),
                         "sec": round(time.time() - t0, 1)})
            log(json.dumps({"prior": model.cfg.prior, "seed": tc.seed, **hist[-1]}))
    return hist


def train_readout(model: WorldModel, data: WindowSet, tc: TrainConfig) -> float:
    """Readout sees encoded real futures only; JEPA weights stay frozen."""
    torch.manual_seed(tc.seed + 1)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.readout.parameters():
        p.requires_grad_(True)
    y, path = torch.from_numpy(data.y), torch.from_numpy(data.path)
    with torch.no_grad():
        t = torch.cat([model.encode(c) for c in y.split(2048)])
    opt = torch.optim.AdamW(model.readout.parameters(), lr=tc.readout_lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc.readout_steps, 1e-4)
    for _ in range(tc.readout_steps):
        i = torch.randint(0, len(t), (128,))
        loss = ((model.decode(t[i][:, None])[:, 0] - path[i]) / SCALE).square().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return float(loss.detach())


@torch.no_grad()
def predict_paths(model: WorldModel, data: WindowSet, K: int = 128, seed: int = 0) -> np.ndarray:
    """(N, K, M, W) sampled logit changes."""
    torch.manual_seed(seed)
    return np.concatenate([model.forecast(c, K)[0].numpy() for c in torch.from_numpy(data.x).split(256)])


def energy_score(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-row Euclidean energy score. samples (N, K, D), truth (N, D)."""
    out = np.empty(len(samples))
    for i in range(0, len(samples), 256):
        s, y = torch.from_numpy(samples[i:i + 256]).float(), torch.from_numpy(truth[i:i + 256]).float()
        K = s.shape[1]
        fit = (s - y[:, None]).norm(dim=-1).mean(1)
        out[i:i + 256] = (fit - torch.cdist(s, s).sum((1, 2)) / (2 * K * (K - 1))).numpy()
    return out


def shuffle_markets(samples: np.ndarray, rng) -> np.ndarray:
    """Re-pair markets across samples: marginals kept, joint structure broken."""
    out = samples.copy()
    for m in range(samples.shape[2]):
        out[:, :, m] = samples[:, rng.permutation(samples.shape[1]), m]
    return out


def config_dict(mc: ModelConfig, tc: TrainConfig) -> dict:
    return {"model": asdict(mc), "train": asdict(tc)}
