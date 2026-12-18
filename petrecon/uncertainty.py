"""Calibrated voxel-wise uncertainty of the posterior mean.

A run with K > 1 samples saves the posterior mean (images) and the per-voxel standard deviation of the K samples
(posterior_std). The interval mean +- kappa * std is calibrated per method and dose by conformal risk control
(Angelopoulos et al. 2022) on the validation split: risk = fraction of brain voxels whose reference lies outside the
interval, one calibration unit per slice (risk averaged over its realisations), alpha = 0.1. kappa is then applied
unchanged to the test splits. Calibration runs use the prior of the test subjects they are applied to.
"""
import os

import numpy as np
import torch

from .data import has_lesions
from .masks import brain_masks, lesion_rois_in_brain

ALPHA = 0.1
KAPPAS = np.round(np.arange(0.05, 30.0001, 0.01), 4)  # grid of interval multipliers searched


def interval_miscoverage(mean, std, ref, mask, kappas, side=None):
    """Fraction of `mask` voxels whose reference lies outside mean +- kappa * std, for each kappa in `kappas`. A voxel
    with std = 0 is covered only if its error is 0. side "above" / "below" counts only references above / below the
    interval (the two add up to the two-sided fraction)."""
    diff = (np.asarray(ref, np.float64) - np.asarray(mean, np.float64))[mask]
    if side is None:
        err = np.abs(diff)
    elif side == "above":
        err = np.where(diff > 0, diff, 0.0)
    elif side == "below":
        err = np.where(diff < 0, -diff, 0.0)
    else:
        raise ValueError(f"side must be None, 'above' or 'below', not {side!r}")
    sd = np.asarray(std, np.float64)[mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, err / np.where(sd > 0, sd, 1.0), np.where(err > 0, np.inf, 0.0))
    kappas = np.atleast_1d(np.asarray(kappas, np.float64))
    return (z[None, :] > kappas[:, None]).mean(1)


def conformal_risk_kappa(risks, kappas, alpha=ALPHA, bound=1.0):
    """Smallest kappa on the ascending grid with n / (n + 1) * mean_i risk_i(kappa) + bound / (n + 1) <= alpha
    (inf if none). risks (n, L): risk of each calibration unit at each kappa."""
    risks, kappas = np.asarray(risks, np.float64), np.asarray(kappas, np.float64)
    assert risks.ndim == 2 and risks.shape[1] == len(kappas) and np.all(np.diff(kappas) > 0)
    n = risks.shape[0]
    ok = n / (n + 1) * risks.mean(0) + bound / (n + 1) <= alpha
    return float(kappas[np.argmax(ok)]) if ok.any() else float("inf")


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(np.ravel(a), np.ravel(b)).statistic)


def load(run_dir):
    """Posterior mean (S, R, H, W), posterior std (S, R, H, W), reference (S, H, W) and slice indices of a run."""
    r = torch.load(os.path.join(run_dir, "reconstruction.pt"), map_location="cpu", weights_only=False)
    assert "posterior_std" in r, f"{run_dir}: no posterior_std (one sample per realisation?)"
    mean, std = r["images"].numpy().astype(np.float64), r["posterior_std"].numpy().astype(np.float64)
    if mean.ndim == 3:  # one realisation
        mean, std = mean[:, None], std[:, None]
    return mean, std, r["ref"].numpy().astype(np.float64), list(r["indices"])


def per_slice_risk(mean, std, ref, masks, kappas):
    """(S, L): miscoverage of the mask voxels at each kappa, averaged over realisations."""
    return np.stack([np.mean([interval_miscoverage(mean[s, k], std[s, k], ref[s], masks[s], kappas)
                              for k in range(mean.shape[1])], 0) for s in range(mean.shape[0])])


def calibrate(run_dir, split, data_dir):
    """kappa of a validation run (brain voxels)."""
    mean, std, ref, idx = load(run_dir)
    return conformal_risk_kappa(per_slice_risk(mean, std, ref, brain_masks(split, data_dir)[idx], KAPPAS), KAPPAS)


def evaluate(run_dir, split, data_dir, kappas):
    """Miscoverage of brain voxels (mean over slices) at each kappa; half-width / mean activity and Spearman(std,
    |error|) at kappas[0]. On lesion splits also lesion and background miscoverage at kappas[0] and std_lesion /
    std_background, over the slices with a scored lesion."""
    mean, std, ref, idx = load(run_dir)
    brain = brain_masks(split, data_dir)[idx]
    keep = [s for s in range(len(idx)) if brain[s].any()]
    mean, std, ref, brain, idx = mean[keep], std[keep], ref[keep], brain[keep], [idx[s] for s in keep]
    risk = per_slice_risk(mean, std, ref, brain, np.asarray(kappas))
    width = np.mean([kappas[0] * std[s][:, brain[s]].mean() / ref[s][brain[s]].mean() for s in range(len(idx))])
    rho = np.mean([np.mean([spearman(std[s, k][brain[s]], np.abs(mean[s, k] - ref[s])[brain[s]])
                            for k in range(mean.shape[1])]) for s in range(len(idx))])
    out = {"miscov": risk.mean(0), "width": float(width), "spearman": float(rho)}
    if has_lesions(split):
        les, bg = lesion_rois_in_brain(split, data_dir)
        les, bg = les[idx].any(1), bg[idx]
        has = [s for s in range(len(idx)) if les[s].any()]
        out["miscov_lesion"] = float(np.mean([per_slice_risk(mean[[s]], std[[s]], ref[[s]], les[[s]], [kappas[0]])[0, 0]
                                              for s in has]))
        out["miscov_bg"] = float(np.mean([per_slice_risk(mean[[s]], std[[s]], ref[[s]], bg[[s]], [kappas[0]])[0, 0]
                                          for s in has]))
        out["std_ratio"] = float(np.mean([std[s][:, les[s]].mean() / std[s][:, bg[s]].mean() for s in has]))
        out["n_lesion_slices"] = len(has)
    return out
