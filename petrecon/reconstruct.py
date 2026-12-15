"""Reconstruct slices of a split with one method.

Methods and their per-dose settings are in configs/methods/*.yaml:
    mlem, mlem_filtered, map_rdp, unet         classical and supervised baselines (deterministic)
    lisch, pet_dds                             diffusion samplers on the unconditional prior; with K > 1 samples per
                                               noise realisation the reconstruction is their mean (posterior mean)

All R noise realisations of a slice are reconstructed as one batch (with K samples each: R x K images, sample k of
realisation r at batch index k R + r). The result dictionary holds
    images (S, R, H, W), ref (S, H, W), indices, kldiv (S, R), runtime_s (S, R) [, posterior_std (S, R, H, W)]
in the units of the reference (reference x scale factor).

Reproducing a seeded run: the seed is set first, then the score network is built (its initialisation draws from the
CPU generator), then the data loader starts (it draws one CPU random number), then each slice's initial noise is drawn
on the CPU and the DDIM noise on the GPU. Keep this order to get the paper's samples.
"""
import functools
import time

import numpy as np
import torch

from .classical import gaussian_postfilter, map_rdp, mlem
from .data import BrainWeb2D
from .likelihood import kl_div
from .projector import DETECTOR_EFFICIENCY, get_projector
from .samplers import LiSchProjection, anchor_em, anchor_gradient, reverse_diffusion

CLASSICAL = ("mlem", "mlem_filtered", "map_rdp", "unet")
DIFFUSION = ("lisch", "pet_dds")


def estimate_scale_factor(osem):
    """Per image: mean OSEM activity over its support (voxels above 1 % of the maximum)."""
    scale_factors = []
    for i in range(osem.shape[0]):
        emission_volume = torch.where(osem[i] > 0.01 * osem[i].max(), 1, 0).sum()
        scale_factors.append(osem[i].sum() / emission_volume)
    return torch.tensor(scale_factors)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reconstruct_diffusion(sampler, settings, prior, data_dir, split, dose, slices, num_samples=1,
                          num_realisations=None, seed=42, device="cuda", progress=True):
    """LiSch or PET-DDS. `prior`: (score, sde, normalisation) from petrecon.prior.load_prior, or a path to a prior
    file (loaded here after seeding, as in the paper's runs)."""
    from .prior import load_prior
    assert sampler in DIFFUSION, sampler
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    score, sde, normalisation = load_prior(prior, device) if isinstance(prior, str) else prior
    assert normalisation == "image_scale", normalisation
    projector = get_projector(device)
    dataset = torch.utils.data.Subset(BrainWeb2D(data_dir, split, dose), slices)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    R = num_realisations or dataset[0]["osem"].shape[0]
    K = int(num_samples)
    images, refs, kldivs, runtimes, post_std, schedule, steps = [], [], [], [], [], [], []
    for batch in loader:
        # realisations become the batch
        osem = torch.swapaxes(batch["osem"], 0, 1)[:R].to(device)
        measurements = torch.swapaxes(batch["measurements"], 0, 1)[:R].to(device)
        contamination = torch.swapaxes(batch["contamination"], 0, 1)[:R, [0], None].to(device)
        attn_factors = torch.swapaxes(batch["attn_factors"], 0, 1)[:R].to(device)
        data_r = (measurements, contamination, attn_factors)
        if K > 1:  # K copies of the data, sample k of realisation r at index k R + r
            rep = lambda t: t.repeat(K, *([1] * (t.dim() - 1)))
            osem, measurements, contamination, attn_factors = map(rep, (osem, measurements, contamination, attn_factors))
        _sync()
        t0 = time.time()
        ref = batch["reference"][:, [0], ...]
        scale_factor = estimate_scale_factor(osem)[:, None, None, None].to(device)
        if sampler == "lisch":
            dc = LiSchProjection(projector, attn_factors, contamination, measurements, scale_factor,
                                 num_steps=settings["num_steps"], mlem_iterations=settings["mlem_iterations"],
                                 delta=settings["delta"])
        else:
            dc = functools.partial(anchor_em if settings["projection"] == "anchor_em" else anchor_gradient,
                                   projector=projector, attn_factors=attn_factors, contamination=contamination,
                                   measurements=measurements, scale_factor=scale_factor,
                                   num_epochs=settings["num_epochs"], beta=settings["beta"])
        x0 = reverse_diffusion(score, sde, dc, R * K, (1, 128, 128), settings["num_steps"], settings["eps"],
                               settings["eta"], device, progress)
        recon = torch.clamp(x0, min=0) * scale_factor
        if K > 1:  # posterior mean over the K samples of each realisation, and the per-voxel std
            samples = recon.reshape(K, R, *recon.shape[1:])
            recon = samples.mean(0)
            post_std.append(samples.std(0)[:, 0].cpu())
        measurements, contamination, attn_factors = data_r
        _sync()
        runtimes.append(torch.full((R,), (time.time() - t0) / R))
        kldivs.append(kl_div(recon, projector, attn_factors, contamination, measurements, 1.)[0][:, 0].cpu())
        images.append(recon[:, 0].cpu())
        refs.append(ref[0, 0].cpu())
        if sampler == "lisch":
            schedule.append(dc.likelihood_schedule.detach().cpu())
            steps.append(torch.stack(dc.likelihood_steps_per_timestep))
    result = {"images": torch.stack(images), "ref": torch.stack(refs), "indices": list(slices),
              "kldiv": torch.stack(kldivs), "runtime_s": torch.stack(runtimes),
              "method": {"lisch": "LiSch", "pet_dds": "PET-DDS"}[sampler], "num_samples": K, "settings": dict(settings),
              "seed": seed, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    if K > 1:
        result["posterior_std"] = torch.stack(post_std)
    if sampler == "lisch":
        result["likelihood_schedule"], result["likelihood_steps"] = schedule, steps
    return result


def reconstruct_classical(method, settings, data_dir, split, dose, slices, num_realisations=None, device="cuda",
                          denoiser=None):
    """MLEM, filtered MLEM, MAP-RDP, or U-Net (MLEM followed by the dose's denoiser: `denoiser` = model from
    petrecon.denoiser.load_denoiser)."""
    assert method in CLASSICAL, method
    assert (method == "unet") == (denoiser is not None), "the U-Net method needs a denoiser"
    projector = get_projector(device)
    dataset = BrainWeb2D(data_dir, split, dose)
    R = num_realisations or dataset[0]["osem"].shape[0]
    images, refs, kldivs, runtimes, iterations = [], [], [], [], []
    for idx in slices:
        b = dataset[idx]
        osem = b["osem"][:R, None].float().to(device)
        measurements = b["measurements"][:R, None].float().to(device)
        contamination = b["contamination"][:R, None, None].float().to(device)
        attn = (b["attn_factors"][:R, None].float() * DETECTOR_EFFICIENCY).to(device)
        _sync()
        t0 = time.time()
        if method == "map_rdp":
            x, n_it = map_rdp(osem, measurements, projector, attn, contamination, float(settings["beta"]),
                              settings["max_iterations"], settings["stop_tol"], float(settings.get("gamma", 2.)))
        else:
            x, n_it = mlem(measurements, projector, attn, contamination, settings["iterations"]), settings["iterations"]
        if method == "mlem_filtered":
            x = torch.from_numpy(gaussian_postfilter(x.cpu().numpy(), settings["fwhm_mm"])).to(x.device)
        if method == "unet":
            with torch.no_grad():
                x = denoiser(x)
        _sync()
        runtimes.append(torch.full((R,), (time.time() - t0) / R))
        kldivs.append(kl_div(x, projector, attn / DETECTOR_EFFICIENCY, contamination, measurements, 1.)[0].squeeze(-1).cpu())
        images.append(x[:, 0].cpu())
        refs.append(b["reference"][0])
        iterations.append(n_it)
    label = {"mlem": "MLEM", "mlem_filtered": "filtered MLEM", "map_rdp": "MAP-RDP", "unet": "U-Net"}[method]
    return {"images": torch.stack(images), "ref": torch.stack(refs), "indices": list(slices),
            "kldiv": torch.stack(kldivs), "runtime_s": torch.stack(runtimes), "iterations_run": iterations,
            "method": label, "num_samples": 1, "settings": dict(settings),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
