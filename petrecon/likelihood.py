"""Poisson data terms. Images (B, 1, H, W), sinograms (B, 1, L), attenuation factors as stored (divided by 30 here)."""
import torch

from .projector import BackProjection, ForwardProjection


def kl_div(x, projector, attn_factors, contamination, measurements, scale_factor):
    """Kullback-Leibler divergence between the measurements and the expected data of clamp(x, 0) * scale_factor,
    per sample (B, 1). Returns (kl, scale_factor)."""
    fwd = ForwardProjection.apply(torch.clamp(x, 0) * scale_factor, projector, attn_factors / 30.)
    fwd = fwd + contamination
    kl = torch.sum(measurements * torch.log(measurements / fwd + 1e-6) - measurements + fwd, axis=[-1])
    return kl, scale_factor


def pll_gradient(x, measurements, projector, attn, contamination):
    """Gradient of the Poisson log-likelihood at x: A^T (y / (A x + c) - 1). `attn`: attenuation x detector efficiency."""
    ratio = measurements / (ForwardProjection.apply(x, projector, attn) + contamination) - torch.ones_like(measurements)
    return BackProjection.apply(ratio, projector, attn)


def sensitivity(measurements, projector, attn):
    """A^T 1, the sensitivity image."""
    return BackProjection.apply(torch.ones_like(measurements), projector, attn)
