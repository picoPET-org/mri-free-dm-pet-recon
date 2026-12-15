import torch

from petrecon.prior import VPSDE
from petrecon.samplers import ddim_step, reverse_diffusion, tweedie


def test_tweedie_inverts_the_forward_mean():
    sde = VPSDE()
    t = torch.full((2,), 0.3)
    x0 = torch.rand(2, 1, 8, 8)
    xt = sde.marginal_prob_mean(t)[:, None, None, None] * x0  # noise-free x(t), score of a point mass: 0 at its mean
    assert torch.allclose(tweedie(torch.zeros_like(xt), xt, sde, t), x0, atol=1e-6)


def test_ddim_step_without_noise_lands_on_the_mean():
    sde = VPSDE()
    t = torch.full((2,), 0.5)
    x0 = torch.rand(2, 1, 8, 8)
    out = ddim_step(sde, torch.zeros_like(x0), x0, t, 0.1, eta=0.0)
    assert torch.allclose(out, sde.marginal_prob_mean(t - 0.1)[:, None, None, None] * x0)


def test_reverse_diffusion_is_seeded():
    sde = VPSDE()
    score = lambda x, t: -x  # any score; the data consistency below keeps the result finite
    dc = lambda x: (torch.clamp(x, 0, 1), None)
    runs = []
    for _ in range(2):
        torch.manual_seed(3)
        runs.append(reverse_diffusion(score, sde, dc, 4, (1, 8, 8), 5, 1e-4, 1.0, "cpu", progress=False))
    assert runs[0].shape == (4, 1, 8, 8) and torch.equal(runs[0], runs[1])
