"""Supervised baseline: a 2D U-Net post-reconstruction denoiser, one network per dose.

Input: the MLEM image at the dose's selected iteration count; target: the reference activity (reference x scale factor).
Each image is divided by its own mean before the network and multiplied back afterwards, so the output scales linearly
with the input; the network predicts a residual on the normalised image. Outputs are clamped at 0 in eval mode only.
Trained with MSE on the normalised images, i.e. an estimate of E[reference | MLEM image].
"""
import torch
from torch import nn


def _block(cin, cout, groups):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(groups, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(groups, cout), nn.SiLU())


class UNetDenoiser(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256), groups=8):
        super().__init__()
        self.channels, self.groups = tuple(channels), groups
        self.down = nn.ModuleList()
        cin = 1
        for c in channels:
            self.down.append(_block(cin, c, groups))
            cin = c
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.upconv.append(nn.ConvTranspose2d(cin, c, 2, stride=2))
            self.up.append(_block(2 * c, c, groups))
            cin = c
        self.out = nn.Conv2d(cin, 1, 1)
        nn.init.zeros_(self.out.weight)  # starts as the identity (residual = 0)
        nn.init.zeros_(self.out.bias)

    def residual(self, z):
        skips = []
        for i, blk in enumerate(self.down):
            z = blk(z if i == 0 else nn.functional.max_pool2d(z, 2))
            skips.append(z)
        for upc, blk, skip in zip(self.upconv, self.up, reversed(skips[:-1])):
            z = blk(torch.cat([upc(z), skip], dim=1))
        return self.out(z)

    def forward(self, x):
        s = x.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        z = x / s
        y = (z + self.residual(z)) * s
        return y if self.training else y.clamp_min(0)

    def normalised_loss(self, x, target):
        """MSE between output and target, both divided by the input's mean (images weigh equally)."""
        s = x.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        z = x / s
        return nn.functional.mse_loss(z + self.residual(z), target / s)


def load_denoiser(ckpt_path, device="cpu"):
    """(model in eval mode, training metadata: dose, MLEM iterations, ...) from a U-Net file."""
    ck = torch.load(ckpt_path, map_location=device)
    net = UNetDenoiser(**ck["arch"]).to(device)
    net.load_state_dict(ck["state_dict"])
    return net.eval(), {k: v for k, v in ck.items() if k != "state_dict"}


# ---------------------------------------------------------------- training ---------------------------------------
# Training pairs: the MLEM image of every training slice at the dose's selected iteration count (input) and its
# reference activity (target), for the 14 training subjects of the 14-subject prior; subject54 for early stopping.
# The 2.5 % training sinograms are made from the 5 % ones by binomial thinning (each count kept with probability 1/2,
# seed 2808): the simulated mean is linear in the dose, so this is distributed as a 2.5 % acquisition.
# Recipe: Adam (learning rate 1e-3), batch 32, seed 0, MSE on mean-normalised images, ReduceLROnPlateau (factor 0.5,
# patience 10) on the early-stopping loss, stop after 30 epochs without improvement or at 500 epochs; the weights with
# the lowest early-stopping loss are kept.
RECIPE = {"arch": {"channels": (32, 64, 128, 256), "groups": 8}, "lr": 1e-3, "batch": 32, "seed": 0,
          "max_epochs": 500, "patience": 30, "plateau_patience": 10, "plateau_factor": 0.5, "augment": None}
MLEM_ITERATIONS = {2.5: 15, 5.0: 25, 10.0: 40, 50.0: 80}  # = configs/methods/unet.yaml
THINNING = {2.5: (5.0, 0.5)}  # dose: (source dose, keep probability)
THINNING_SEED = 2808


def prepare_denoiser_data(data_dir, dose, device="cuda", batch=64, limit=0, log=print):
    """MLEM inputs and targets for one dose. Returns a dict: input, target (N, 1, 128, 128), split (0 training /
    1 early stopping), subject, index (row of clean/train.pt), dose, num_iterations, thinned_from, keep_probability."""
    import os
    from .classical import mlem
    from .data import dose_str
    from .projector import DETECTOR_EFFICIENCY, get_projector
    from .training import EARLY_STOPPING_SUBJECT, TRAIN_SUBJECTS, train_subject_ids
    from .data import UNSEEN_SUBJECTS
    src_dose, keep = THINNING.get(float(dose), (float(dose), 1.0))
    clean = torch.load(os.path.join(data_dir, "clean", "train.pt"), map_location="cpu", mmap=True)
    noisy = torch.load(os.path.join(data_dir, "noisy", f"train_{dose_str(src_dose)}.pt"), map_location="cpu", mmap=True)
    ids = train_subject_ids(clean["mri"])
    exclude = [TRAIN_SUBJECTS.index(s) for s in UNSEEN_SUBJECTS]
    holdout = TRAIN_SUBJECTS.index(EARLY_STOPPING_SUBJECT)
    rows = [i for i, s in enumerate(ids) if s not in exclude]
    split = torch.tensor([int(ids[i] == holdout) for i in rows])
    if limit:
        rows, split = rows[:limit], split[:limit]
    n_it = MLEM_ITERATIONS[float(dose)]
    projector = get_projector(device)
    gen = torch.Generator().manual_seed(THINNING_SEED)
    inputs = []
    for b in range(0, len(rows), batch):
        r = rows[b:b + batch]
        meas = noisy["measurements"][r].float()
        if keep < 1:
            meas = torch.binomial(meas, torch.full_like(meas, keep), generator=gen)
        attn = noisy["attn_factors"][r].float() * DETECTOR_EFFICIENCY
        cont = noisy["contamination_factor"][r].float()[:, :, None] * keep
        inputs.append(mlem(meas.to(device), projector, attn.to(device), cont.to(device), n_it).cpu())
        log(f"  {b + len(r)} / {len(rows)} slices")
    x = torch.cat(inputs)
    target = clean["reference"][rows].float() * (noisy["scale_factor"][rows].float() * keep)[:, :, None, None]
    return {"input": x, "target": target, "split": split, "subject": torch.tensor([ids[i] for i in rows]),
            "index": torch.tensor(rows), "dose": float(dose), "num_iterations": n_it, "thinned_from": src_dose,
            "keep_probability": keep}


@torch.no_grad()
def early_stopping_loss(net, x, y, batch=128):
    net.train()  # normalised_loss bypasses the output clamp; the network has no dropout or batch norm
    return sum(net.normalised_loss(x[i:i + batch], y[i:i + batch]).item() * len(x[i:i + batch])
               for i in range(0, len(x), batch)) / len(x)


def train_denoiser(data, out_dir, device="cuda", max_epochs=None, log=print):
    """Train on the output of prepare_denoiser_data; writes <out_dir>/unet_dose<dose>.pt (lowest early-stopping loss)
    and returns its path."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(RECIPE["seed"])
    tr, va = data["split"] == 0, data["split"] == 1
    xt, yt = data["input"][tr].to(device), data["target"][tr].to(device)
    xv, yv = data["input"][va].to(device), data["target"][va].to(device)
    net = UNetDenoiser(**RECIPE["arch"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=RECIPE["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=RECIPE["plateau_factor"],
                                                       patience=RECIPE["plateau_patience"])
    dose = float(data["dose"])
    path = os.path.join(out_dir, f"unet_dose{dose:g}.pt")
    meta = {"arch": RECIPE["arch"], "dose": dose, "num_iterations": int(data["num_iterations"]), "recipe": RECIPE}
    gen = torch.Generator(device="cpu").manual_seed(RECIPE["seed"])
    best, since = float("inf"), 0
    log(f"dose {dose:g} %: {len(xt)} training / {len(xv)} early-stopping slices; "
        f"epoch 0 early-stopping loss {early_stopping_loss(net, xv, yv):.6f} (identity = MLEM input)")
    for ep in range(1, (max_epochs or RECIPE["max_epochs"]) + 1):
        net.train()
        perm = torch.randperm(len(xt), generator=gen).to(device)
        run = 0.0
        for i in range(0, len(xt), RECIPE["batch"]):
            idx = perm[i:i + RECIPE["batch"]]
            opt.zero_grad(set_to_none=True)
            loss = net.normalised_loss(xt[idx], yt[idx])
            loss.backward()
            opt.step()
            run += loss.item() * len(idx)
        vl = early_stopping_loss(net, xv, yv)
        sched.step(vl)
        if vl < best:
            best, since = vl, 0
            torch.save({**meta, "state_dict": net.state_dict(), "epoch": ep, "val_loss": vl}, path)
        else:
            since += 1
        log(f"epoch {ep} | training {run / len(xt):.6f} | early stopping {vl:.6f} | best {best:.6f} | "
            f"lr {opt.param_groups[0]['lr']:.1e}")
        if since >= RECIPE["patience"]:
            log(f"early stop at epoch {ep}")
            break
    return path
