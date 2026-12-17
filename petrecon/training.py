"""Training of the unconditional prior: denoising score matching on the VP-SDE (Song et al. 2021).

Training data: the reference images of the training split (clean/train.pt: 19 BrainWeb subjects x 3 simulations).
Each slice is divided by its mean activity over its support ("image_scale") and multiplied by a random factor in
[0.5, 1.5) (drawn per slice, per epoch). One subject (subject54) is held out for early stopping: every `val_every`
epochs the denoising loss of the exponential moving average (EMA) of the weights is computed on its slices with fixed
random numbers; the best EMA weights are the prior. Training stops after `patience` evaluations without improvement
or at `epochs`. The 14-subject prior also leaves out the four unseen test subjects.

Recipe of the released priors: U-Net of prior.DEFAULT_ARCH, batch 32, Adam (learning rate 1e-4), EMA decay 0.999 from
step 50, at most 2000 epochs, held-out loss every 10 epochs, patience 10, 6 data-loader workers (they draw the random
intensity factors, so the worker count is part of the recipe). prior_14subj.pt was trained with seed 0;
prior_18subj.pt without a seed. GPU training is not bit-reproducible; retraining gives a statistically equivalent
prior, not the same weights.
"""
import hashlib
import logging
import os
import sys
import time

import torch

from .prior import VPSDE, build_score_network

TRAIN_SUBJECTS = ("subject05", "subject06", "subject18", "subject20", "subject38", "subject41", "subject42", "subject43",
                  "subject44", "subject45", "subject46", "subject47", "subject48", "subject49", "subject50", "subject51",
                  "subject52", "subject53", "subject54")  # order of the slices in clean/train.pt
EARLY_STOPPING_SUBJECT = "subject54"

DEFAULT_ARCH = {"image_size": 128, "in_channels": 1, "model_channels": 64, "out_channels": 1, "num_res_blocks": 3,
                "attention_resolutions": [32, 16, 8], "channel_mult": (1, 2, 2, 4, 4), "conv_resample": True, "dims": 2,
                "num_heads": 4, "num_head_channels": -1, "num_heads_upsample": -1, "use_scale_shift_norm": True,
                "resblock_updown": False, "use_new_attention_order": False, "max_period": 0.005}
DEFAULT_SDE = {"beta_min": 0.1, "beta_max": 20}
RECIPE = {"batch_size": 32, "lr": 1e-4, "ema_decay": 0.999, "ema_start": 50, "epochs": 2000, "val_every": 10,
          "patience": 10, "num_workers": 6}


def train_subject_ids(mri):
    """Subject index (position in TRAIN_SUBJECTS) of every slice of clean/train.pt. The file stores subject -> 3
    simulations -> slices; the simulations of a subject share the MRI exactly, so a subject starts where an unseen MRI
    slice follows a repeated one."""
    seen, ids, s, prev_new = set(), [], -1, False
    for x in mri:
        h = hashlib.md5(x.contiguous().cpu().numpy().tobytes()).hexdigest()
        new = h not in seen
        if new and not prev_new:
            s += 1
        ids.append(s)
        seen.add(h)
        prev_new = new
    return ids


class PriorTrainingData(torch.utils.data.Dataset):
    """Reference slices of the training split. part "train": all subjects but `holdout` and `exclude`; "holdout":
    only the `holdout` subjects. Items: (1, 128, 128), normalised and randomly scaled."""

    def __init__(self, data_dir, part="train", holdout=(), exclude=()):
        clean = torch.load(os.path.join(data_dir, "clean", "train.pt"), map_location="cpu")
        self.reference, self.mri = clean["reference"], clean["mri"]
        holdout = [TRAIN_SUBJECTS.index(s) for s in holdout]
        exclude = [TRAIN_SUBJECTS.index(s) for s in exclude]
        if holdout or exclude:
            ids = train_subject_ids(self.mri)
            keep = [i for i, s in enumerate(ids) if s not in exclude and (s in holdout) == (part == "holdout")]
            self.reference, self.mri = self.reference[keep], self.mri[keep]

    def __len__(self):
        return self.reference.shape[0]

    def __getitem__(self, idx):
        reference = self.reference[idx, ...].float()
        emission_volume = torch.where(reference > 0)[0].shape[0]
        reference = reference / float(reference.sum() / emission_volume)
        return reference * (0.5 + torch.rand(1))


def dsm_loss(model, x, sde, eps=1e-5):
    """Denoising score-matching loss: t ~ U(eps, 1), x(t) = mean(t) x + std(t) z, loss = mean |std(t) s(x(t), t) + z|^2."""
    random_t = torch.rand(x.shape[0], device=x.device) * (1. - eps) + eps
    z = torch.randn_like(x)
    mean, std = sde.marginal_prob(x, random_t)
    score = model(mean + z * std[:, None, None, None], random_t)
    return torch.mean(torch.sum((score * std[:, None, None, None] + z) ** 2, dim=(1, 2, 3)))


class ExponentialMovingAverage:
    """EMA of the parameters (from score_sde_pytorch): decay min(decay, (1 + n) / (10 + n)) at update n."""

    def __init__(self, parameters, decay):
        self.decay, self.num_updates = decay, 0
        self.shadow_params = [p.clone().detach() for p in parameters if p.requires_grad]
        self.collected_params = []

    def update(self, parameters):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        with torch.no_grad():
            for s, p in zip(self.shadow_params, [p for p in parameters if p.requires_grad]):
                s.sub_((1.0 - decay) * (s - p))

    def copy_to(self, parameters):
        for s, p in zip(self.shadow_params, [p for p in parameters if p.requires_grad]):
            p.data.copy_(s.data)

    def store(self, parameters):
        self.collected_params = [p.clone() for p in parameters]

    def restore(self, parameters):
        for c, p in zip(self.collected_params, parameters):
            p.data.copy_(c.data)


def heldout_loss(score, ema, sde, data, device):
    """Denoising loss of the EMA weights on the held-out slices, with fixed random numbers (the training random state
    is saved and restored)."""
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(12345)
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=False, num_workers=0)
    ema.store(score.parameters())
    ema.copy_to(score.parameters())
    score.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for b, xb in enumerate(loader):
            torch.manual_seed(1000 + b)
            total += dsm_loss(score, xb.to(device), sde).item() * len(xb)
            n += len(xb)
    ema.restore(score.parameters())
    score.train()
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return total / n


def prior_file(score, ema, arch, sde_args):
    """The released prior format with the EMA weights."""
    ema.store(score.parameters())
    ema.copy_to(score.parameters())
    sd = {k: v.detach().cpu().clone() for k, v in score.state_dict().items()}
    ema.restore(score.parameters())
    return {"arch": arch, "sde": sde_args, "normalisation": "image_scale", "state_dict": sd}


def train_prior(data_dir, out_dir, exclude=(), holdout=(EARLY_STOPPING_SUBJECT,), seed=None, device="cuda",
                recipe=None, arch=None, log=None, subset=None):
    """Train a prior; writes <out_dir>/prior.pt (best held-out EMA weights), checkpoint.pt (last epoch) and
    train.log. `subset`: (n_train, n_holdout) first slices only, for tests."""
    recipe = {**RECIPE, **(recipe or {})}
    arch = arch or DEFAULT_ARCH
    os.makedirs(out_dir, exist_ok=True)
    log = log or _logger(out_dir)
    sde = VPSDE(**DEFAULT_SDE)
    if seed is not None:
        import numpy as np
        torch.manual_seed(seed)
        np.random.seed(seed)
    score = build_score_network(arch, sde)
    train = PriorTrainingData(data_dir, "train", holdout, exclude)
    val = PriorTrainingData(data_dir, "holdout", holdout, exclude) if holdout else None
    if subset:
        train.reference, val.reference = train.reference[:subset[0]], val.reference[:subset[1]]
        
    loader = torch.utils.data.DataLoader(train, batch_size=recipe["batch_size"],
                                        shuffle=True, num_workers=recipe["num_workers"])
    log.info("prior training: %d training slices, %d held-out slices (%s); excluded %s; seed %s; recipe %s",
             len(train), len(val) if val else 0, ", ".join(holdout) or "none", ", ".join(exclude) or "none", seed, recipe)
    score = score.to(device)
    optimizer = torch.optim.Adam(score.parameters(), lr=recipe["lr"])
    ema, best, since = None, float("inf"), 0
    for epoch in range(recipe["epochs"]):
        t0, total, n = time.time(), 0.0, 0
        score.train()
        for idx, batch in enumerate(loader):
            x = batch.to(device)
            loss = dsm_loss(score, x, sde)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(score.parameters(), max_norm=float("inf"))  # norm only (no clipping)
            optimizer.step()
            total, n = total + loss.item() * x.shape[0], n + x.shape[0]
            if epoch == 0 and idx == recipe["ema_start"]:
                ema = ExponentialMovingAverage(score.parameters(), decay=recipe["ema_decay"])
            if idx > recipe["ema_start"] or epoch > 0:
                ema.update(score.parameters())
        log.info("epoch %d | training loss %.5f | %.0f s", epoch + 1, total / n, time.time() - t0)
        torch.save({"epoch": epoch + 1, "model": score.state_dict(), "ema": ema.shadow_params,
                    "ema_updates": ema.num_updates}, os.path.join(out_dir, "checkpoint.pt"))
        if val is not None and (epoch + 1) % recipe["val_every"] == 0:
            vl = heldout_loss(score, ema, sde, val, device)
            if vl < best:
                best, since = vl, 0
                torch.save(prior_file(score, ema, arch, DEFAULT_SDE), os.path.join(out_dir, "prior.pt"))
            else:
                since += 1
            log.info("epoch %d | held-out loss %.5f | best %.5f | evaluations since best %d", epoch + 1, vl, best, since)
            if recipe["patience"] and since >= recipe["patience"]:
                log.info("early stop at epoch %d", epoch + 1)
                break
    if val is None:
        torch.save(prior_file(score, ema, arch, DEFAULT_SDE), os.path.join(out_dir, "prior.pt"))
    return score, ema


def _logger(out_dir):
    log = logging.getLogger(f"train-{out_dir}")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(os.path.join(out_dir, "train.log")), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(h)
    return log
