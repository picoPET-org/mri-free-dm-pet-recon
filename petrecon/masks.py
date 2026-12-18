"""Brain masks and lesion regions used for scoring.

Brain masks (data/masks/brain_<subject>.npz) hold one 128 x 128 mask per 2 mm slice of the subject: the voxels
enclosed by the skull (scalp and skull removed, grey / white matter components kept, holes filled), downsampled with
the same 2 x 2 x 2 averaging as the reference images and thresholded at 0.5. A split's slices map to mask slices by
their slice numbers.

Lesions are scored only if at least 90 % of the lesion region lies inside the brain mask; the background region is
intersected with the brain mask. Cold lesions (_cold splits) are scored only if, in addition, their true contrast (mean
reference activity in the lesion / in the background region) is at most 0.8, so that the contrast recovery
denominator is at least 0.2; this rule was fixed from the reference images before any cold-lesion reconstruction.
"""
import os

import numpy as np
import torch

MASK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "masks")
LESION_MIN_FRAC_IN_BRAIN = 0.9
COLD_MAX_TRUE_CONTRAST = 0.8


def subject(split):
    """BrainWeb subject of a split: subject04 for val*, dev*, else the split's subject (subject05_lesion -> subject05)."""
    if split.startswith(("val", "dev")):
        return "subject04"
    return split.split("_")[0]


def slice_numbers(split, data_dir):
    """2 mm slice number of every slice of a split. The development test sets use the test slice list stored with
    subject04's mask; the other splits store their slice numbers."""
    if split in ("dev", "dev_lesion"):
        return np.load(os.path.join(MASK_DIR, "brain_subject04.npz"))["test_slice_numbers"]
    return torch.load(os.path.join(data_dir, "clean", f"{split}.pt"), map_location="cpu")["slice_numbers"].numpy()


def brain_masks(split, data_dir):
    """(N, 128, 128) boolean brain mask of every slice of a split."""
    m = np.load(os.path.join(MASK_DIR, f"brain_{subject(split)}.npz"))
    lookup = {int(s): i for i, s in enumerate(m["slice_numbers"])}
    return m["brain"][[lookup[int(s)] for s in slice_numbers(split, data_dir)]]


def lesion_rois(split, data_dir):
    """Lesion regions (N, 3, 128, 128) and background regions (N, 128, 128) as simulated, boolean."""
    c = torch.load(os.path.join(data_dir, "clean", f"{split}.pt"), map_location="cpu")
    return c["tumour_rois"].numpy() > 0, c["background"][:, 0].numpy() > 0


def lesion_rois_in_brain(split, data_dir, min_frac=LESION_MIN_FRAC_IN_BRAIN):
    """Lesion regions with >= min_frac of their voxels in the brain mask (others emptied), background within the brain;
    on cold-lesion splits also only lesions with a true contrast <= COLD_MAX_TRUE_CONTRAST."""
    les, bg = lesion_rois(split, data_dir)
    brain = brain_masks(split, data_dir)
    les = les.copy()
    for s in range(len(les)):
        for k in range(les.shape[1]):
            n = les[s, k].sum()
            if n and (les[s, k] & brain[s]).sum() < min_frac * n:
                les[s, k] = False
    bg = bg & brain
    if split.endswith("_cold"):
        ref = torch.load(os.path.join(data_dir, "clean", f"{split}.pt"), map_location="cpu")["reference"][:, 0].numpy()
        for s in range(len(les)):
            for k in range(les.shape[1]):
                if les[s, k].any() and (not bg[s].any()
                                        or ref[s][les[s, k]].mean() / ref[s][bg[s]].mean() > COLD_MAX_TRUE_CONTRAST):
                    les[s, k] = False
    return les, bg
