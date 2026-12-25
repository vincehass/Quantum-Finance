"""Latent-action priors over n-bit codes, all with the same interface.

sample(h, K)      -> (B, K, n) codes in {0, 1}
log_prob(h, z)    -> (B, K) differentiable in the prior's parameters
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..quantum import cudaq_backend
from ..quantum.layout import CircuitLayout
from ..quantum.statevector import BornCircuit


class Prior(nn.Module):
    n: int

    def sample(self, h, K):  # pragma: no cover - interface
        raise NotImplementedError

    def log_prob(self, h, z):  # pragma: no cover - interface
        raise NotImplementedError

    def sample_log_prob(self, h, K):
        z = self.sample(h, K)
        return z, self.log_prob(h, z)


class QCBMPrior(Prior):
    """Conditional Born machine, Eqs. (3)-(4). `backend` picks the sampler:

    ideal  torch statevector, exact Born probabilities
    cudaq  CUDA-Q shots on the configured target
    `readout_flip` applies an independent bit-flip channel to samples.
    """

    def __init__(self, d: int, layout: CircuitLayout, hidden: int = 48, trainable: bool = True):
        super().__init__()
        self.layout, self.n = layout, layout.n
        self.circuit = BornCircuit(layout)
        self.cond = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.SiLU(),
                                  nn.Linear(hidden, layout.layers * layout.n))
        nn.init.zeros_(self.cond[-1].weight)
        nn.init.zeros_(self.cond[-1].bias)
        self.offset = nn.Parameter(0.05 * torch.randn(layout.layers, layout.n))
        self.terminal = nn.Parameter(torch.zeros(layout.n))
        self.backend = "ideal"
        self.readout_flip = 0.0
        if not trainable:
            for p in self.parameters():
                p.requires_grad_(False)

    def angles(self, h):
        a = self.cond(h).view(-1, self.layout.layers, self.n) + self.offset
        first = torch.zeros_like(self.offset)
        first[0] = math.pi / 2
        return a + first

    def probs(self, h):
        return self.circuit.probs(self.angles(h), self.terminal)

    @torch.no_grad()
    def sample_from_angles(self, body, terminal, K):
        """body (B, L, n), terminal (n,) or (B, n)."""
        if self.backend == "cudaq":
            term = terminal.expand(body.shape[0], -1) if terminal.dim() == 1 else terminal
            z = np.stack([cudaq_backend.sample_codes(self.layout, b.numpy(), t.numpy(), K)
                          for b, t in zip(body.double().cpu(), term.double().cpu())])
            z = torch.as_tensor(z, dtype=torch.float32, device=body.device)
        else:
            p = self.circuit.probs(body, terminal)
            z = self.circuit.index_to_code(torch.multinomial(p, K, replacement=True))
        if self.readout_flip > 0:
            z = (z - (torch.rand_like(z) < self.readout_flip).float()).abs()
        return z

    def sample(self, h, K):
        with torch.no_grad():
            return self.sample_from_angles(self.angles(h), self.terminal, K)

    def log_prob(self, h, z):
        p = self.probs(h)
        return torch.log(p.gather(1, self.circuit.code_to_index(z)).clamp_min(1e-12))

    def sample_log_prob(self, h, K):
        """One circuit simulation serves both the draws and their gradients."""
        p = self.probs(h)
        i = torch.multinomial(p.detach(), K, replacement=True)
        return self.circuit.index_to_code(i), torch.log(p.gather(1, i).clamp_min(1e-12))


class MixturePrior(Prior):
    """Bernoulli mixture with R components (Mixture-R)."""

    def __init__(self, d, n, R=4, hidden=48):
        super().__init__()
        self.n, self.R = n, R
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.SiLU(),
                                 nn.Linear(hidden, R * (n + 1)))

    def _split(self, h):
        o = self.net(h)
        return o[:, :self.R], o[:, self.R:].view(-1, self.R, self.n)

    @torch.no_grad()
    def sample(self, h, K):
        w, b = self._split(h)
        r = torch.multinomial(w.softmax(-1), K, replacement=True)
        p = torch.sigmoid(b).gather(1, r[..., None].expand(-1, -1, self.n))
        return torch.bernoulli(p)

    def log_prob(self, h, z):
        w, b = self._split(h)
        ll = -F.binary_cross_entropy_with_logits(
            b[:, None].expand(-1, z.shape[1], -1, -1), z[:, :, None].expand(-1, -1, self.R, -1),
            reduction="none").sum(-1)
        return torch.logsumexp(ll + w.log_softmax(-1)[:, None], -1)


class ARGRUPrior(Prior):
    """Autoregressive bits from a shared GRU cell."""

    def __init__(self, d, n, hidden=48):
        super().__init__()
        self.n = n
        self.init = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden))
        self.cell = nn.GRUCell(1, hidden)
        self.out = nn.Linear(hidden, 1)

    def _run(self, h, K, z=None):
        s = self.init(h).repeat_interleave(K, 0)
        prev = torch.zeros(s.shape[0], 1, device=h.device)
        bits, lp = [], 0.0
        for j in range(self.n):
            s = self.cell(prev, s)
            lo = self.out(s)
            b = torch.bernoulli(torch.sigmoid(lo)) if z is None else z.reshape(-1, self.n)[:, j:j + 1]
            lp = lp - F.binary_cross_entropy_with_logits(lo, b, reduction="none")
            bits.append(b); prev = b
        B = h.shape[0]
        return torch.cat(bits, 1).view(B, K, self.n), lp.view(B, K)

    @torch.no_grad()
    def sample(self, h, K):
        return self._run(h, K)[0]

    def log_prob(self, h, z):
        return self._run(h, z.shape[1], z)[1]


PRIORS = ("entangled-qcbm", "product-qcbm", "mixture-4", "ar-gru", "frozen-qcbm", "deterministic")


def make_prior(name: str, d: int, layout: CircuitLayout) -> Prior | None:
    if name == "deterministic":
        return None
    if name in ("entangled-qcbm", "product-qcbm", "frozen-qcbm"):
        lay = CircuitLayout(layout.markets, layout.bits, layout.layers, name != "product-qcbm")
        return QCBMPrior(d, lay, trainable=name != "frozen-qcbm")
    if name.startswith("mixture-"):
        return MixturePrior(d, layout.n, int(name.split("-")[1]))
    if name == "ar-gru":
        return ARGRUPrior(d, layout.n)
    raise ValueError(f"unknown prior {name!r}; choose from {PRIORS}")
