"""Energy score and VISReg, following Sections 3.3, A.3 and F.3 of the paper."""
from __future__ import annotations

import torch


def rho(u, v, beta: float = 0.5, eps: float = 1e-4):
    """Generalised distance of Eq. (18); beta=1 with eps->0 is Euclidean / sqrt(d)."""
    sq = (u - v).square().mean(-1)
    return (sq + eps**2).pow(beta / 2) - eps**beta


def energy_terms(pred, target, beta: float = 0.5):
    """pred (B, K, D), target (B, D). Returns loss and leave-one-out prior cost."""
    K = pred.shape[1]
    fit = rho(pred, target[:, None], beta)                       # (B, K)
    sq = pred.square().sum(-1)                                   # (B, K, K) below
    gram = torch.bmm(pred, pred.transpose(1, 2))
    d2 = ((sq[:, :, None] + sq[:, None] - 2 * gram) / pred.shape[-1]).clamp_min(0)
    pair = (d2 + 1e-8).pow(beta / 2) - 1e-4**beta
    off = pair.sum(-1) - torch.diagonal(pair, dim1=1, dim2=2)
    loss = fit.mean(1) - off.sum(1) / (2 * K * (K - 1))
    cost = (fit - off / (K - 1)).detach()                        # Eq. (12)
    return loss, cost


def pair_energy_terms(pred, target, markets: int, beta: float = 0.5):
    """Mean energy score over all two-market subsets.

    Each subset score is proper, so the sum is proper too. The full joint score
    barely reacts to cross-market dependence when only one future is observed;
    two-market scores react much more. This is an addition to the paper.
    """
    B, K, D = pred.shape
    p, t = pred.view(B, K, markets, -1), target.view(B, markets, -1)
    loss, cost, count = 0.0, 0.0, 0
    for a in range(markets):
        for b in range(a + 1, markets):
            e, c = energy_terms(p[:, :, [a, b]].flatten(2), t[:, [a, b]].flatten(1), beta)
            loss, cost, count = loss + e, cost + c, count + 1
    return loss / count, cost / count


def visreg(v, shape_weight: float = 1.0, projections: int = 128,
           center_weight: float = 1.0, scale_weight: float = 10.0):
    B, d = v.shape
    mu, s = v.mean(0), v.std(0, unbiased=False)
    center = mu.square().mean()
    scale = (s - 1).square().mean()
    loss = center_weight * center + scale_weight * scale
    if shape_weight > 0:
        vn = (v - mu) / (s.detach() + 1e-6)
        w = torch.randn(d, projections, device=v.device)
        w = w / w.norm(dim=0, keepdim=True)
        q = torch.arange(1, B + 1, device=v.device) / (B + 1)
        gauss = torch.distributions.Normal(0.0, 1.0).icdf(q)
        proj = (vn @ w).sort(dim=0).values
        loss = loss + shape_weight * (proj - gauss[:, None]).square().mean()
    return loss
