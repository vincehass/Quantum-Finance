"""Turn sampled rollouts into the numbers a trader reads."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..alloc.problem import Candidate, payoff_covariance
from ..trading.strategy import View
from .world_model import WorldModel


@dataclass
class Forecast:
    cluster_id: str
    markets: list[str]
    ts: float
    mid: np.ndarray            # (M,)
    paths: np.ndarray          # (K, M, S) raw probability paths
    codes: np.ndarray | None   # (K, n) latent bits
    shrink: float
    model: str
    first: int = 16            # steps in the first horizon

    @property
    def view(self) -> View:
        # Trading uses the first horizon only: that is what was calibrated.
        return View(self.cluster_id, self.markets, self.mid, self.paths[..., self.first - 1], self.shrink)

    def rows(self) -> list[dict]:
        v = self.view
        fair, sd = v.fair, v.scenarios.std(0)
        up = (v.scenarios > v.mid).mean(0)
        return [{"market_id": m, "fair": float(fair[i]), "edge": float(fair[i] - v.mid[i]),
                 "raw": float(v.scenarios[:, i].mean()), "sd": float(sd[i]),
                 "p_up": float(up[i])} for i, m in enumerate(self.markets)]

    def joint(self, keep: np.ndarray | None = None) -> dict:
        """P(A resolves YES and B resolves YES), against the independent product.

        Uses the covariance the allocator uses: scenario covariance plus the
        Bernoulli variance left until settlement, clipped to what two
        probabilities allow.
        """
        s = self.view.believed if keep is None else self.view.believed[keep]
        c = [Candidate(m, "YES", [1.0], float(s[:, i].mean()), s[:, i], {"cluster": "one"})
             for i, m in enumerate(self.markets)]
        cov, p = payoff_covariance(c), s.mean(0)
        ind = np.outer(p, p)
        j = np.clip(ind + cov, np.maximum(p[:, None] + p[None] - 1, 0), np.minimum(p[:, None], p[None]))
        np.fill_diagonal(j, p)
        d = s - s.mean(0)
        sd = np.sqrt((d**2).mean(0)) + 1e-9
        return {"p": p.tolist(), "joint": j.tolist(), "independent": ind.tolist(),
                "corr": ((d.T @ d) / len(d) / np.outer(sd, sd)).tolist()}

    def what_if(self, market: str, direction: str) -> dict:
        """Condition on one market finishing the horizon up or down.

        This slices sampled scenarios. It says what the model associates with
        the move, not what causes it.
        """
        if market not in self.markets:
            raise ValueError(f"{market} is not in {self.cluster_id}")
        i, v = self.markets.index(market), self.view
        s = v.believed
        # Compare with the median, so that "up" always has scenarios behind it.
        med = np.median(s[:, i])
        keep = s[:, i] > med if direction == "up" else s[:, i] < med
        if keep.sum() < 2:
            return {"n": int(keep.sum()), "enough": False}
        se = s[keep].std(0, ddof=1) / np.sqrt(keep.sum())
        return {"market": market, "direction": direction, "n": int(keep.sum()), "enough": bool(keep.sum() >= 30),
                "before": v.fair.tolist(), "after": s[keep].mean(0).tolist(), "se": se.tolist(), **self.joint(keep)}

    def branches(self, top: int = 4) -> list[dict]:
        """Group scenarios by which markets end up and which end down."""
        end = self.paths[..., self.first - 1] > self.mid
        key = (end * 2 ** np.arange(end.shape[1])).sum(1)
        out = []
        for k, n in Counter(key.tolist()).most_common(top):
            out.append({"signs": ["up" if (k >> m) & 1 else "down" for m in range(end.shape[1])],
                        "prob": n / len(key), "path": self.paths[key == k].mean(0).round(4).tolist()})
        return out

    def latent(self, bits: int = 3) -> dict | None:
        """What the latent action register did on this observation."""
        if self.codes is None or self.codes.shape[1] == 0 or np.allclose(self.codes, 0.5):
            return None
        z = 1 - 2 * self.codes
        d = z - z.mean(0)
        sd = d.std(0) + 1e-9
        words = Counter("".join(str(int(b)) for b in row) for row in self.codes)
        end = self.paths[..., self.first - 1] - self.mid
        moves = []
        for m in range(len(self.markets)):
            loc = self.codes[:, m * bits:(m + 1) * bits] @ (2 ** np.arange(bits - 1, -1, -1))
            moves.append([None if not (loc == c).any() else float(end[loc == c, m].mean()) for c in range(2**bits)])
        return {"z": z.mean(0).tolist(), "zz": ((d.T @ d) / len(d) / np.outer(sd, sd)).tolist(),
                "top": [{"code": w, "p": n / len(self.codes)} for w, n in words.most_common(6)], "moves": moves}

    def to_dict(self, samples: int = 24) -> dict:
        q = np.quantile(self.paths, [.1, .5, .9], axis=0)
        return {"cluster_id": self.cluster_id, "markets": self.markets, "ts": self.ts, "model": self.model,
                "shrink": self.shrink, "mid": self.mid.tolist(), "K": len(self.paths),
                "p10": q[0].round(4).tolist(), "p50": q[1].round(4).tolist(), "p90": q[2].round(4).tolist(),
                "samples": self.paths[:samples].round(4).tolist(), "rows": self.rows(), "branches": self.branches(),
                "latent": self.latent(), "horizon": self.first}


def forecast(model: WorldModel, name: str, cluster_id: str, markets: list[str], ctx: dict, K: int = 256,
             steps: int = 1, shrink: float | None = None) -> Forecast:
    paths, codes = model.rollout(ctx, K, steps)
    return Forecast(cluster_id, markets[:model.cfg.markets], ctx.get("ts", 0.0), np.asarray(ctx["mid"][-1], float),
                    paths, codes, float(model.edge_shrink) if shrink is None else shrink, name, model.cfg.window)
