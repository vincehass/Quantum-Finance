"""Quantum-JEPA for a cluster of linked markets.

encoder    f_xi    one shared MLP per market; h concatenates the markets
prior      p_theta conditional QCBM or a classical baseline
predictor  P_psi   residual transition, one local code per market
readout            trained later with everything above frozen
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..data.features import DYN, IN_DIM, KNOTS, SCALE, SIDE, W, sigmoid, view_features
from ..quantum.layout import CircuitLayout
from .priors import QCBMPrior, make_prior


@dataclass
class ModelConfig:
    prior: str = "entangled-qcbm"
    markets: int = 4
    bits: int = 3
    layers: int = 4
    d_market: int = 8
    hidden: int = 64
    local_codes: bool = True   # each market's predictor sees only its own bits
    window: int = W

    @property
    def d(self) -> int:
        return self.markets * self.d_market

    @property
    def d_context(self) -> int:
        """Encoded state, each market's level, then the shared clocks and category."""
        return self.d + self.markets + SIDE - 1


class Predictor(nn.Module):
    """Eqs. (5)-(6) with a market-identity offset and optional local-code mask."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        n, H = c.markets * c.bits, c.hidden
        self.c = c
        self.u1, self.u2 = nn.Linear(n, H), nn.Linear(H, H)
        self.ident = nn.Parameter(0.1 * torch.randn(c.markets, H))
        self.ctx = nn.Linear(c.d_context, H)
        self.w1, self.w2 = nn.Linear(3 * H, H), nn.Linear(H, c.d_market)
        mask = torch.ones(c.markets, n)
        if c.local_codes:
            mask = torch.zeros(c.markets, n)
            for m in range(c.markets):
                mask[m, m * c.bits:(m + 1) * c.bits] = 1
        self.register_buffer("mask", mask)

    def forward(self, h, z):
        """Context h (B, d_context), codes z (B, K, n) -> (B, K, d)."""
        B, K, _ = z.shape
        c = self.c
        if c.local_codes and K > 2**c.bits:
            # Each market sees only its own bits, so 2**bits evaluations cover
            # every joint code. Look the rest up.
            every = torch.arange(2**c.bits, device=z.device)
            w = 2 ** torch.arange(c.bits - 1, -1, -1, device=z.device)
            rows = ((every[:, None] // w) % 2).float().repeat(1, c.markets)
            table = self.forward(h, rows.expand(B, -1, -1)).view(B, -1, c.markets, c.d_market)
            idx = (z.view(B, K, c.markets, c.bits) * w).sum(-1).long()
            return table.gather(1, idx[..., None].expand(-1, -1, -1, c.d_market)).flatten(2)
        s = (2 * z - 1)[:, :, None] * self.mask              # (B, K, M, n)
        u = F.silu(self.u2(F.silu(self.u1(s) + self.ident)))
        ctx = self.ctx(h)[:, None, None].expand_as(u)
        delta = self.w2(F.silu(self.w1(torch.cat([ctx, u, ctx * u], -1))))
        return h[:, None, :self.c.d] + delta.reshape(B, K, -1)


class WorldModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden
        self.encoder = nn.Sequential(nn.Linear(DYN, H), nn.SiLU(), nn.Linear(H, H), nn.SiLU(),
                                     nn.Linear(H, cfg.d_market))
        self.predictor = Predictor(cfg)
        self.prior = make_prior(cfg.prior, cfg.d_context, CircuitLayout(cfg.markets, cfg.bits, cfg.layers))
        self.readout = nn.Sequential(nn.Linear(cfg.d_market, H), nn.SiLU(), nn.Linear(H, KNOTS))
        # Knot k is the mean of steps 2k and 2k+1, so it sits at 2k + 1.5 on a
        # clock where the anchor is 0. Interpolate from zero at the anchor.
        at = np.concatenate([[0.0], np.arange(KNOTS) * (W // KNOTS) + (W // KNOTS + 1) / 2])
        grid = np.stack([np.interp(np.arange(1, W + 1), at, row) for row in np.eye(KNOTS + 1)[1:]])
        self.register_buffer("interp", torch.tensor(grid, dtype=torch.float32))
        # Set after training: how much of the predicted drift is believed.
        self.register_buffer("edge_shrink", torch.zeros(()))

    @property
    def n(self) -> int:
        return self.cfg.markets * self.cfg.bits

    def encode(self, x):
        return self.encoder(x[..., :DYN]).flatten(1)

    def context(self, x):
        """Encoded observation joined with what is known in advance."""
        return torch.cat([self.encode(x), x[:, :, DYN], x[:, 0, DYN + 1:]], -1)

    def sample_codes(self, h, K):
        if self.prior is None:
            return torch.full((h.shape[0], K, self.n), 0.5, device=h.device)
        return self.prior.sample(h, K)

    def decode(self, t):
        """(B, K, d) -> (B, K, M, W) logit change from the anchor."""
        B, K, _ = t.shape
        return self.readout(t.view(B, K, self.cfg.markets, -1)) @ self.interp * SCALE

    @torch.no_grad()
    def forecast(self, x, K=128):
        h = self.context(x)
        z = self.sample_codes(h, K)
        return self.decode(self.predictor(h, z)), z

    @torch.no_grad()
    def rollout(self, ctx: dict, K: int = 128, steps: int = 1):
        """Recursive scenarios for one cluster.

        ctx holds the last W steps: mid, spread, imbalance, volume (W, M),
        ttr, ttc (W,) and category. Returns probability paths (K, M, steps*W)
        and the first-step codes. Later steps re-encode decoded prices, hold
        liquidity at its last value and advance the clocks.
        """
        from ..data.features import logit
        M = self.cfg.markets
        lg = logit(np.asarray(ctx["mid"], float))
        lgs = np.repeat(lg[None], K, 0)                                  # (K, W, M)
        spread, imb, vol = (np.asarray(ctx[k], float) for k in ("spread", "imbalance", "volume"))
        ttr, ttc = np.asarray(ctx["ttr"], float), np.asarray(ctx["ttc"], float)
        out, codes = [], None
        for s in range(steps):
            anchor = lgs[:, -1]
            if s == 0:
                x = view_features(lg, spread, imb, vol, ttr, ttc, anchor[0], ctx["category"])
                delta, z = self.forecast(torch.from_numpy(x)[None], K)
                delta, codes = delta[0].numpy(), z[0].numpy()
            else:
                x = np.stack([view_features(lgs[k], spread, imb, vol, ttr, ttc, anchor[k], ctx["category"])
                              for k in range(K)])
                delta = self.forecast(torch.from_numpy(x), 1)[0][:, 0].numpy()
            path = anchor[:, None] + delta.transpose(0, 2, 1)            # (K, W, M)
            out.append(sigmoid(path))
            lgs = path
            hold = lambda a: np.repeat(a[-1:], W, 0)
            spread, imb, vol = hold(spread), np.zeros_like(imb), hold(vol)
            ttr = np.maximum(ttr[-1] - np.arange(1, W + 1), 0)
            ttc = ttc[-1] - np.arange(1, W + 1)
            ttc = np.where(ttc > 0, ttc, np.inf)
        return np.concatenate(out, 1).transpose(0, 2, 1), codes

    def set_backend(self, backend: str, readout_flip: float = 0.0):
        if isinstance(self.prior, QCBMPrior):
            self.prior.backend, self.prior.readout_flip = backend, readout_flip
        elif backend == "cudaq":
            raise ValueError(f"{self.cfg.prior} has no circuit to run on CUDA-Q")

    def save(self, path, **meta):
        torch.save({"cfg": asdict(self.cfg), "state": self.state_dict(), "meta": meta}, path)

    @staticmethod
    def load(path) -> tuple["WorldModel", dict]:
        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = WorldModel(ModelConfig(**blob["cfg"]))
        m.load_state_dict(blob["state"])
        m.eval()
        return m, blob["meta"]
