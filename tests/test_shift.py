"""The parameter-shift path must point the same way as the exact gradient."""
import numpy as np
import torch

from qpm.data.features import windows
from qpm.data.synthetic import make_dataset
from qpm.model.losses import rho
from qpm.model.trainer import TrainConfig, parameter_shift_step, train_world_model
from qpm.model.world_model import ModelConfig, WorldModel


def test_shift_gradient_matches_exact_gradient():
    torch.manual_seed(0)
    m = WorldModel(ModelConfig(layers=1, markets=2, bits=1))
    c, t = torch.randn(1, m.cfg.d_context), torch.randn(1, m.cfg.d) * 2
    m.predictor.w2.weight.data *= 20       # codes must matter, or the gradient is all shot noise
    pr = m.prior
    pars = [p for p in pr.parameters() if p.requires_grad]
    # Reference: exact expectation over all four codes, differentiated by autograd.
    codes = torch.tensor([[a, b] for a in (0., 1.) for b in (0., 1.)])
    with torch.no_grad():
        q = m.predictor(c, codes[None])[0]
        fit, pair = rho(q, t), rho(q[:, None], q[None])
    p = pr.probs(c)[0]
    loss = (p * fit).sum() - 0.5 * p @ pair @ p
    ref = torch.cat([g.flatten() for g in torch.autograd.grad(loss, pars)])
    tc = TrainConfig(gradient="shift", shots=4000)
    acc = torch.zeros_like(ref)
    for _ in range(40):
        for x in pars: x.grad = None
        parameter_shift_step(pr, c, t, m.predictor, 2000, tc)
        acc += torch.cat([(x.grad if x.grad is not None else torch.zeros_like(x)).flatten() for x in pars]) / 40
    cos = torch.nn.functional.cosine_similarity(acc, ref, dim=0)
    assert cos > 0.95 and 0.8 < acc.norm() / ref.norm() < 1.25


def test_shift_training_runs_with_readout_noise():
    w = windows(make_dataset(12, seed=1), 16)
    m = WorldModel(ModelConfig())
    before = m.prior.terminal.detach().clone()
    tc = TrainConfig(steps=6, batch=16, warm_encoder=1, warm_prior=2, gradient="shift", shots=64, readout_flip=0.02)
    train_world_model(m, w, tc, log=lambda *_: None)
    assert not torch.equal(before, m.prior.terminal) and np.isfinite(m.prior.terminal.detach().numpy()).all()
