"""Simulated 2D BrainWeb PET data (made by scripts/simulate_data.py, petrecon/simulation.py).

A split is stored as two files in the data folder:
    clean/<split>.pt         reference activity, attenuation map, lesion regions (lesion splits), slice numbers
    noisy/<split>_<dose>.pt  for each dose: noisy sinograms, attenuation factors, background (scatter and randoms) level,
                             the stored OSEM reconstruction and the scale factor; R noise realisations per slice

Doses are percentages of the full count level: 2.5, 5, 10 and 50; val and dev also at 7.5 and 25 (doses without
selected settings, for the dose-transfer comparison). Lesion splits: _lesion (three hot lesions per slice) and _cold
(cold lesions, the unseen subjects at 2.5, 5 and 10 %).
"""
import os

import torch

DOSES = (2.5, 5.0, 10.0, 50.0)
EXTRA_DOSES = (7.5, 25.0)  # val and dev only; no settings were selected at these doses

SPLITS = {
    "train": "training slices of 19 BrainWeb subjects (prior and U-Net training)",
    "val": "subject04, second simulation (setting selection)",
    "val_lesion": "subject04, second simulation, with hot lesions",
    "dev": "subject04, development test set",
    "dev_lesion": "subject04, development test set with hot lesions",
}
for _s in ("05", "18", "42", "45"):
    SPLITS[f"subject{_s}"] = f"subject{_s}, unseen test subject"
    SPLITS[f"subject{_s}_lesion"] = f"subject{_s}, unseen test subject with hot lesions"
    SPLITS[f"subject{_s}_cold"] = f"subject{_s}, unseen test subject with cold lesions (lesion regions of _lesion)"

UNSEEN_SUBJECTS = ("subject05", "subject18", "subject42", "subject45")


LESION_SUFFIXES = ("_lesion", "_cold")


def base_split(split):
    """Split without its lesion suffix (subject05_cold -> subject05): the slice list in configs/splits."""
    for suffix in LESION_SUFFIXES:
        if split.endswith(suffix):
            return split[:-len(suffix)]
    return split


def has_lesions(split):
    return split.endswith(LESION_SUFFIXES)


def dose_str(dose):
    """File-name form of a dose: 2.5 -> '2.5', 5.0 -> '5'."""
    return str(int(float(dose))) if float(dose).is_integer() else str(dose)


def read_slices(path):
    """Slice indices from a text file: one integer per line, '#' starts a comment line."""
    with open(path) as f:
        return [int(line) for line in f if line.strip() and not line.startswith("#")]


def load_split(data_dir, split, dose):
    """(clean, noisy) dictionaries of a split and dose."""
    clean = torch.load(os.path.join(data_dir, "clean", f"{split}.pt"), map_location="cpu")
    noisy = torch.load(os.path.join(data_dir, "noisy", f"{split}_{dose_str(dose)}.pt"), map_location="cpu")
    return clean, noisy


class BrainWeb2D(torch.utils.data.Dataset):
    """One item per slice: all stored noise realisations of that slice.

    Items are dictionaries:
        reference     (1, H, W)  reference activity in the units of the reconstructions (reference x scale factor)
        scale_factor  (R,)
        osem          (R, H, W)  stored OSEM reconstruction (1 iteration, 34 subsets)
        measurements  (R, L)     noisy sinogram
        contamination (R,)       background (scatter and randoms) level per bin
        attn_factors  (R, L)     attenuation factors
        background, lesion_rois  (lesion splits only) background region (1, H, W) and lesion regions (3, H, W)
    """

    def __init__(self, data_dir, split, dose, data=None):
        self.split, self.dose = split, dose
        self.clean, self.noisy = data if data is not None else load_split(data_dir, split, dose)
        self.lesions = "tumour_rois" in self.clean

    def __len__(self):
        return self.clean["reference"].shape[0]

    def __getitem__(self, idx):
        scale_factor = self.noisy["scale_factor"][idx]
        item = {"reference": self.clean["reference"][idx, ...].float() * scale_factor[[0]],
                "scale_factor": scale_factor,
                "osem": self.noisy["osem"][idx, ...].float(),
                "measurements": self.noisy["measurements"][idx, ...].float(),
                "contamination": self.noisy["contamination_factor"][idx],
                "attn_factors": self.noisy["attn_factors"][idx, ...].float()}
        if self.lesions:
            item["background"] = self.clean["background"][idx, ...].float()
            item["lesion_rois"] = self.clean["tumour_rois"][idx, ...].float()
        return item
