"""Classical reconstructions: MLEM, Gaussian post-filter (filtered MLEM) and MAP with the relative difference prior.

Images are in absolute units (the reference x scale factor). `attn`: the stored attenuation factors x the detector
efficiency (1/30).
"""
import numpy as np
import torch
from scipy import ndimage

from .likelihood import pll_gradient
from .projector import BackProjection, ForwardProjection

VOXEL_MM = 2.0


def mlem(measurements, projector, attn, contamination, num_iterations):
    """MLEM from a uniform image."""
    sens = BackProjection.apply(torch.ones_like(measurements), projector, attn)
    x = torch.ones_like(sens)
    for _ in range(num_iterations):
        ratio = measurements / (ForwardProjection.apply(x, projector, attn) + contamination)
        x = x / torch.clamp(sens, 1e-9) * BackProjection.apply(ratio, projector, attn)
    return x


def mlem_checkpoints(measurements, projector, attn, contamination, iterations):
    """MLEM images after each number of iterations in `iterations` (one run): {iterations: image}."""
    sens = BackProjection.apply(torch.ones_like(measurements), projector, attn)
    x = torch.ones_like(sens)
    saved = {}
    for it in range(1, max(iterations) + 1):
        ratio = measurements / (ForwardProjection.apply(x, projector, attn) + contamination)
        x = x / torch.clamp(sens, 1e-9) * BackProjection.apply(ratio, projector, attn)
        if it in iterations:
            saved[it] = x.clone()
    return saved


def gaussian_postfilter(images, fwhm_mm, voxel_mm=VOXEL_MM):
    """Isotropic Gaussian of the given FWHM (mm) over the last two axes; 0 returns the input. Zero padding."""
    if not fwhm_mm:
        return images
    sigma = fwhm_mm / (2 * np.sqrt(2 * np.log(2))) / voxel_mm
    sig = [0.0] * (images.ndim - 2) + [sigma, sigma]
    return ndimage.gaussian_filter(np.asarray(images, dtype=np.float32), sigma=sig, mode="constant")


# ---------------------------------------------------------------- MAP with the relative difference prior ----------
# Preconditioned gradient ascent on PLL + beta * RDP (Nuyts et al. 2002, Eq. 15), started from the stored OSEM, at most
# `num_iterations` iterations, stopped when the squared change of the batch-mean objective falls below `stop_tol`.
# The preconditioner is 1 / (sens / x + beta * RDP curvature). gamma is the RDP edge parameter (2 = the original prior).

def rdp_neighbours(x):
    """(B, 1, H, W) -> (B, 9, H, W): the 3 x 3 neighbourhood of every voxel (index 4 = the voxel itself)."""
    rows = [1, 1, 1, 0, 0, 0, -1, -1, -1]
    columns = [1, 0, -1, 1, 0, -1, 1, 0, -1]
    x_neighbours = x.clone().repeat(1, 9, 1, 1)
    for i in range(9):
        x_neighbours[:, [i]] = torch.roll(x, shifts=(rows[i], columns[i]), dims=(-2, -1))
    return x_neighbours


def rdp_gradient(x, x_neighbours, gamma=2.):
    """Gradient of -sum (x - n)^2 / (x + n + gamma |x - n|)."""
    xr = x.repeat(1, 9, 1, 1)
    if gamma == 2:
        num = (xr - x_neighbours) * (2 * torch.abs(xr - x_neighbours) + xr + 3 * x_neighbours)
        den = torch.clamp((xr + x_neighbours + 2 * torch.abs(xr - x_neighbours)) ** 2, 1e-9)
        return -(num / den).sum(dim=1, keepdim=True)
    num = (xr - x_neighbours) * (gamma * torch.abs(xr - x_neighbours) + xr + 3 * x_neighbours)
    den = torch.clamp((xr + x_neighbours + gamma * torch.abs(xr - x_neighbours)) ** 2, 1e-9)
    return -(num / den).sum(dim=1, keepdim=True)


def rdp_preconditioner(x, x_neighbours, sens, beta, gamma=2.):
    first = torch.clamp(sens, 1e-9) / (x + 1e-9)
    xr = x.repeat(1, 9, 1, 1)
    second = 16 * x_neighbours ** 2 / torch.clamp((xr + x_neighbours + gamma * torch.abs(xr - x_neighbours)) ** 3, 1e-9)
    return 1 / (first + beta * second.sum(dim=1, keepdim=True))


def rdp_objective(x, x_neighbours, measurements, projector, attn, contamination, beta, gamma=2.):
    """Batch mean of -KL(y, A x + c) - beta * RDP(x)."""
    y_pred = ForwardProjection.apply(x, projector, attn) + contamination
    kl = -(measurements * torch.log(measurements / y_pred + 1e-9) + (y_pred - measurements)).sum(-1)
    xr = x.repeat(1, 9, 1, 1)
    rdp = -beta * ((xr - x_neighbours) ** 2 / (xr + x_neighbours + gamma * torch.abs(xr - x_neighbours))).sum(
        dim=1, keepdim=True).sum(-1).sum(-1)
    return (kl + rdp).mean()


def map_rdp(osem, measurements, projector, attn, contamination, beta, num_iterations, stop_tol, gamma=2.):
    """Returns (image, iterations run)."""
    sens = BackProjection.apply(torch.ones_like(measurements), projector, attn).detach()
    x_old = osem.clone().detach()
    prev = rdp_objective(x_old, rdp_neighbours(x_old), measurements, projector, attn, contamination, beta, gamma)
    it = 0
    for it in range(1, num_iterations + 1):
        x_neighbours = rdp_neighbours(x_old)
        precond = rdp_preconditioner(x_old, x_neighbours, sens, beta, gamma).detach()
        grad = (pll_gradient(x_old, measurements, projector, attn, contamination)
                + beta * rdp_gradient(x_old, x_neighbours, gamma)).detach()
        x_old = torch.clamp(x_old + precond * grad, 0)
        new = rdp_objective(x_old, x_neighbours, measurements, projector, attn, contamination, beta, gamma)
        if (new - prev) ** 2 < stop_tol:
            break
        prev = new
    return x_old, it
