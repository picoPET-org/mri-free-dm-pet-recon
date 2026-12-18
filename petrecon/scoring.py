"""Score reconstructions of a split as in the paper: brain-mask and whole-image metrics; on lesion splits (hot or cold)
also lesion contrast recovery, lesion bias and background variability (petrecon/masks.py: which lesions are scored)."""
import csv
import json

import numpy as np

from .data import has_lesions, load_split
from .masks import brain_masks, lesion_rois_in_brain
from .metrics import evaluate


def score(images, refs, split, slices, data_dir, extras=None):
    """images (S, R, H, W) and refs (S, H, W) of dataset `slices` of `split` -> (per_slice, summary)."""
    brain = brain_masks(split, data_dir)[slices]
    if not has_lesions(split):
        return evaluate(images, refs, brain=brain, extras=extras, slice_ids=slices)
    les, bg = lesion_rois_in_brain(split, data_dir)
    return evaluate(images, refs, brain=brain, lesions=les[slices], background=bg[slices], extras=extras,
                    slice_ids=slices)


def score_result(result, split, dose, data_dir, data=None):
    """Score a reconstruction result (see petrecon.reconstruct) and the stored OSEM of the same slices.

    Checks that the result's reference images are those of the data. Returns
    {"per_slice", "summary", "per_slice_osem", "summary_osem"}."""
    slices = [int(i) for i in result["indices"]]
    S = len(slices)
    images = result["images"].numpy().reshape(S, -1, *result["images"].shape[-2:])
    refs = result["ref"].numpy().reshape(S, *result["ref"].shape[-2:])
    R = images.shape[1]
    extras = {k: np.asarray(result[k]).reshape(S, R) for k in ("kldiv", "runtime_s") if k in result}
    clean, noisy = data if data is not None else load_split(data_dir, split, dose)
    sf = noisy["scale_factor"][slices, 0].numpy()
    expect = clean["reference"][slices, 0].numpy() * sf[:, None, None]
    assert np.allclose(refs, expect, rtol=1e-5, atol=1e-6), "reference images do not match the data"
    per_slice, summary = score(images, refs, split, slices, data_dir, extras)
    osem = noisy["osem"][slices, :R].numpy()
    per_slice_o, summary_o = score(osem, refs, split, slices, data_dir)
    return {"per_slice": per_slice, "summary": summary, "per_slice_osem": per_slice_o, "summary_osem": summary_o}


def write_scores(per_slice, summary, csv_path, json_path, meta=None):
    """Per-slice scores as CSV, summary (and `meta`) as JSON."""
    fields = list(dict.fromkeys(k for row in per_slice for k in row))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_slice)
    with open(json_path, "w") as f:
        json.dump({"meta": meta or {}, "summary": summary}, f, indent=2)
