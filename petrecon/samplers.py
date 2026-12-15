"""Reverse diffusion with data consistency: LiSch and PET-DDS on an unconditional VP-SDE prior.

Both samplers run the same loop (decomposed diffusion sampling, Chung et al. 2023, with a DDIM update, Song et al.
2021): at each of `num_steps` time steps from t = 1 to t = eps,
    1. Tweedie estimate x0 = (x + s(x, t) std(t)^2) / mean(t) from the score network,
    2. data consistency on clamp(x0, 0): LiSch or the PET-DDS anchor projection (below),
    3. DDIM step to the next time step with stochasticity eta.
The result is the data-consistent x0 of the last step.

LiSch (likelihood scheduling, Webber et al., arXiv:2412.04339): MLEM from a uniform image records its Poisson
log-likelihood (PLL) over `mlem_iterations` iterations; interpolated to the time steps, this is the schedule. At each
step, preconditioned gradient ascent (step `delta`) raises the PLL of x0 until it reaches the step's target; the last
step is interpolated so the target is met exactly.

PET-DDS (Singh et al. 2024): `num_epochs` iterations that maximise PLL(x) - beta/2 ||x - x0||^2, either by MAP-EM
(closed form per voxel, "anchor_em") or by a preconditioned gradient step ("anchor").

All images inside the samplers are divided by the scale factor (mean activity of the stored OSEM over its support).
"""
import numpy as np
import torch
from tqdm import tqdm

from .likelihood import pll_gradient
from .projector import BackProjection, ForwardProjection


# ---------------------------------------------------------------- diffusion steps ----------------------------------
def score_in_chunks(score, x, t, chunk_size=20):
    """Score network output for a large batch, `chunk_size` images at a time."""
    if x.shape[0] <= chunk_size:
        return score(x, t).detach()
    chunks = np.array_split(np.arange(x.shape[0]), int(np.ceil(x.shape[0] / chunk_size)))
    s = score(x[chunks[0]], t[chunks[0]]).detach()
    for idx in chunks[1:]:
        s = torch.cat([s, score(x[idx], t[idx]).detach()], dim=0)
    return s


def tweedie(s, x, sde, t):
    """E[x(0) | x(t)] from the score."""
    update = x + s * sde.marginal_prob_std(t)[:, None, None, None].pow(2)
    return update * sde.marginal_prob_mean(t)[:, None, None, None].pow(-1)


def ddim_step(sde, s, x0, t, step_size, eta):
    """DDIM update from time t to t - step_size given the (data-consistent) x0 estimate."""
    mean_prev = sde.marginal_prob_mean(t - step_size)[:, None, None, None]
    mean_t = sde.marginal_prob_mean(t)[:, None, None, None]
    std_t = sde.marginal_prob_std(t)[:, None, None, None]
    tbeta = ((1 - mean_prev.pow(2)) / (1 - mean_t.pow(2))).pow(.5) * (1 - mean_t.pow(2) * mean_prev.pow(-2)).pow(.5)
    x0 = x0 * mean_prev
    e = -std_t * s
    deterministic = torch.sqrt(1 - mean_prev.pow(2) - tbeta.pow(2) * eta ** 2) * e
    stochastic = eta * tbeta * torch.randn_like(x0)
    return x0 + deterministic + stochastic


def reverse_diffusion(score, sde, data_consistency, batch_size, image_shape, num_steps, eps, eta, device,
                      progress=True):
    """Run the sampler; returns the data-consistent x0 of the last step (batch_size, *image_shape).

    The initial noise is drawn on the CPU and moved to `device`; the DDIM noise is drawn on `device`."""
    time_steps = np.linspace(1., eps, num_steps)
    step_size = time_steps[0] - time_steps[1]
    x = sde.prior_sampling([batch_size, *image_shape]).to(device)
    x0 = None
    for i in tqdm(range(num_steps), disable=not progress):
        t = torch.ones(batch_size, device=device) * time_steps[i]
        s = score_in_chunks(score, x, t)
        x0, _ = data_consistency(torch.clamp(tweedie(s, x, sde, t), 0.))
        x = ddim_step(sde, s, x0, t, step_size, eta).detach()
    return x0


# ---------------------------------------------------------------- PET-DDS data consistency -------------------------
def anchor_em(x, projector, attn_factors, contamination, measurements, scale_factor, num_epochs, beta):
    """Maximise PLL(x) - beta/2 ||x - x_anchor||^2 by MAP-EM: each epoch maximises the separable EM surrogate in closed
    form (positive root of beta x^2 + (sens - beta x_anchor) x - sens x_em = 0). Monotone for every beta > 0;
    tends to MLEM as beta -> 0 and to x_anchor as beta -> inf."""
    assert beta > 0, "beta must be positive"
    x_anchor = torch.clamp(scale_factor * x.clone().detach(), 0)
    sens = BackProjection.apply(torch.ones_like(measurements), projector, attn_factors / 30.).detach()
    sens_c = torch.clamp(sens, 1e-9)
    x_old = torch.clamp(x_anchor.clone(), 1e-9)
    for _ in range(num_epochs):
        grad = pll_gradient(x_old, measurements, projector, attn_factors / 30., contamination).detach()
        x_em = torch.clamp(x_old * (1 + grad / sens_c), 0)  # MLEM update
        b = sens - beta * x_anchor
        sq = torch.sqrt(b ** 2 + 4 * beta * sens * x_em)
        x_new = torch.where(b > 0, 2 * sens * x_em / torch.clamp(b + sq, 1e-12), (sq - b) / (2 * beta))
        x_old = torch.clamp(x_new, 1e-9)
    return x_old / scale_factor, scale_factor


def anchor_gradient(x, projector, attn_factors, contamination, measurements, scale_factor, num_epochs, beta):
    """The same objective as anchor_em, by preconditioned gradient ascent (preconditioner x / sens)."""
    x_anchor = scale_factor * x.clone().detach()
    sens = BackProjection.apply(torch.ones_like(measurements), projector, attn_factors / 30.).detach()
    x_old = scale_factor * x.clone().detach()
    for _ in range(num_epochs):
        preconditioner = (x_old + 1e-9) / torch.clamp(sens, 1e-9)
        gradient_1 = pll_gradient(x_old, measurements, projector, attn_factors / 30., contamination).detach()
        gradient_2 = beta * (x_anchor - x_old).detach()
        x_new = torch.clamp(x_old.detach() + preconditioner * (gradient_1 + gradient_2), 1e-9)
        x_old = x_new
    return x_new / scale_factor, scale_factor


# ---------------------------------------------------------------- LiSch data consistency ---------------------------
class LiSchProjection:
    def __init__(self, projector, attn_factors, contamination, measurements, scale_factor, num_steps, mlem_iterations,
                 delta):
        self.projector = projector
        self.attn_factors = attn_factors
        self.contamination = contamination
        self.measurements = measurements
        self.scale_factor = scale_factor
        self.num_steps = num_steps
        self.mlem_iterations = mlem_iterations
        self.delta = delta
        self.sens_img = BackProjection.apply(torch.ones_like(measurements), projector, attn_factors / 30.).detach()
        self.likelihood_values_last = []  # PLL reached at each time step
        self.likelihood_steps_per_timestep = []  # gradient steps taken at each time step
        self.likelihood_schedule = self._build_likelihood_schedule()

    def _preconditioner(self, x):
        p = torch.clamp(x, 1e-4) / torch.clamp(self.sens_img, 1e-9)
        return torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)

    def pll(self, x):
        """Poisson log-likelihood of x (absolute units) per sample."""
        fwd = ForwardProjection.apply(torch.clamp(x, 0.0), self.projector, self.attn_factors / 30.)
        fwd = fwd + self.contamination
        pll = self.measurements * torch.log(fwd + 1e-6) - fwd - torch.lgamma(self.measurements + 1)
        return pll.reshape(self.measurements.shape[0], -1).sum(dim=-1)

    def _pll_grad(self, x):
        return pll_gradient(x, self.measurements, self.projector, self.attn_factors / 30., self.contamination).detach()

    def _build_likelihood_schedule(self):
        x_old = torch.ones((self.measurements.shape[0], 1, *self.sens_img.shape[-2:]), device=self.measurements.device,
                           dtype=self.measurements.dtype) * self.scale_factor
        plls = []
        for _ in range(self.mlem_iterations):
            plls.append(self.pll(x_old).detach().cpu())
            gradient = self._pll_grad(x_old)
            x_old = torch.clamp(x_old + self._preconditioner(x_old) * gradient, 0.0)
        plls = torch.stack(plls).numpy()
        schedule = np.zeros((self.measurements.shape[0], self.num_steps))
        xs, mlem_xs = np.linspace(0, 1, self.num_steps), np.linspace(0, 1, plls.shape[0])
        for i in range(self.measurements.shape[0]):
            schedule[i] = np.interp(xs, mlem_xs, plls[:, i])
        return torch.tensor(schedule, device=self.measurements.device, dtype=self.measurements.dtype)

    def __call__(self, x):
        """Raise the PLL of x (divided by the scale factor) to this time step's target."""
        x_old = torch.clamp(x, 0.0) * self.scale_factor
        target = self.likelihood_schedule[:, len(self.likelihood_values_last)]
        pll_value = self.pll(x_old)
        its = torch.zeros(self.measurements.shape[0], device=x.device, dtype=torch.int32)
        while (pll_value < target).any():
            active = pll_value < target
            x_prev, pll_prev = x_old.clone(), pll_value.clone()
            gradient = self._pll_grad(x_old)
            x_new = torch.clamp(x_old + self.delta * self._preconditioner(x_old) * gradient * active[:, None, None, None],
                                0.0)
            pll_new = self.pll(x_new)
            crossed = active & (pll_new >= target)
            if crossed.any():  # interpolate the last step so the target is met exactly
                alpha = (target[crossed] - pll_prev[crossed]) / (pll_new[crossed] - pll_prev[crossed] + 1e-9)
                x_new[crossed] = alpha[:, None, None, None] * x_new[crossed] + (1 - alpha[:, None, None, None]) * x_prev[crossed]
                pll_new[crossed] = target[crossed]
            x_old, pll_value = x_new.detach(), pll_new.detach()
            its += active.to(torch.int32)
        self.likelihood_values_last.append(pll_value.cpu())
        self.likelihood_steps_per_timestep.append(its.cpu())
        return torch.nan_to_num(x_old / self.scale_factor, nan=0.0, posinf=0.0, neginf=0.0), self.scale_factor
