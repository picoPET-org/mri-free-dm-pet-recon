"""Unconditional score-based prior: a U-Net score network for the variance-preserving SDE (Song et al. 2021).

A prior file (`prior_18subj.pt`, `prior_14subj.pt`) holds
    arch           U-Net arguments
    sde            {"beta_min": 0.1, "beta_max": 20}
    normalisation  "image_scale": images are divided by their mean activity before the network (see samplers)
    state_dict     network weights (the exponential moving average kept during training)
"""
import torch

from .unet import OpenAiUNetModel


class VPSDE:
    """Variance-preserving SDE, beta(t) = beta_min + t (beta_max - beta_min), t in [0, 1]."""

    def __init__(self, beta_min=0.1, beta_max=20):
        self.beta_min, self.beta_max = beta_min, beta_max

    def _log_mean_coeff(self, t):
        return -0.25 * t ** 2 * (self.beta_max - self.beta_min) - 0.5 * t * self.beta_min

    def sde(self, x, t):
        beta_t = self.beta_min + t * (self.beta_max - self.beta_min)
        return -0.5 * beta_t[:, None, None, None] * x, torch.sqrt(beta_t)

    def marginal_prob_mean(self, t):
        """Scale of x(0) in the mean of p(x(t) | x(0))."""
        return torch.exp(self._log_mean_coeff(t))

    def marginal_prob_std(self, t):
        """Standard deviation of p(x(t) | x(0)); also scales the network output."""
        return torch.sqrt(1. - torch.exp(2. * self._log_mean_coeff(t)))

    def marginal_prob(self, x, t):
        return torch.exp(self._log_mean_coeff(t)[:, None, None, None]) * x, self.marginal_prob_std(t)

    def prior_sampling(self, shape):
        """x(1) ~ N(0, I), drawn on the CPU (the default generator)."""
        return torch.randn(*shape)


def build_score_network(arch, sde):
    """A U-Net with freshly initialised weights. Building it draws from the CPU random generator, so build it after
    seeding and before drawing any noise to reproduce a seeded run."""
    return OpenAiUNetModel(**arch, marginal_prob_std=sde.marginal_prob_std)


def load_prior(path, device="cuda"):
    """(score network in eval mode on `device`, SDE, normalisation) from a prior file."""
    ck = torch.load(path, map_location="cpu")
    sde = VPSDE(**ck["sde"])
    score = build_score_network(ck["arch"], sde)
    score.load_state_dict(ck["state_dict"])
    score.eval()
    score.to(device)
    return score, sde, ck["normalisation"]
