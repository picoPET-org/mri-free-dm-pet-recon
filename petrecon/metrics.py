"""Image metrics. Every method is scored with these functions.

Images are scored raw, in the units of the reference (reference x scale factor); there is no gain matching.
Shapes: images (S, R, H, W) = slices x noise realisations; references (S, H, W); masks (S, H, W) boolean; lesion regions
(S, 3, H, W) boolean (empty channels allowed). Per-slice values are averaged over realisations first; the summary is the
mean / std / median over slices.
"""
import numpy as np
from skimage.metrics import structural_similarity

PER_REALISATION = ["psnr", "ssim", "psnr_brain", "ssim_brain", "nrmse_brain", "crc", "lesion_bias"]


# ---------------------------------------------------------------- one image --------------------------------------
def psnr(x, ref, mask=None):
    """PSNR with data range = reference range; inside `mask` if given (range and MSE inside the mask)."""
    if mask is not None:
        x, ref = x[mask], ref[mask]
    gt = np.asarray(ref)
    mse = np.mean((np.asarray(x) - gt) ** 2)
    if mse == 0.:
        return float("inf")
    data_range = np.max(gt) - np.min(gt)
    return float(20 * np.log10(data_range) - 10 * np.log10(mse))


def ssim(x, ref, mask=None):
    """SSIM with data range = reference range. Inside `mask`: the mean of the SSIM map over the mask, with the data range
    of the reference inside the mask."""
    if mask is None:
        gt = np.asarray(ref)
        return float(structural_similarity(x, gt, data_range=np.max(gt) - np.min(gt)))
    rng = float(ref[mask].max() - ref[mask].min())
    _, smap = structural_similarity(x, ref, data_range=rng, full=True)
    return float(smap[mask].mean())


def nrmse(x, ref, mask):
    return float(np.linalg.norm((x - ref)[mask]) / np.linalg.norm(ref[mask]))


def crc(x, ref, lesions, background):
    """Contrast recovery coefficient, mean over the lesions present: (mean_lesion / mean_bg - 1) / (true_lesion /
    true_bg - 1), true values from the reference."""
    b, b_t = x[background].mean(), ref[background].mean()
    vals = []
    for roi in lesions:
        if roi.any():
            a, a_t = x[roi].mean(), ref[roi].mean()
            vals.append(0.0 if (a == 0 and b == 0) else (a / b - 1) / (a_t / b_t - 1))
    return float(np.mean(vals)) if vals else float("nan")


def lesion_bias(x, ref, lesions):
    """(mean_lesion - true_lesion) / true_lesion, mean over the lesions present."""
    vals = [(x[roi].mean() - ref[roi].mean()) / ref[roi].mean() for roi in lesions if roi.any()]
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------- across realisations ----------------------------
def background_variability(xs, background):
    """Per-voxel std over realisations divided by the per-voxel mean (clamped at 1e-9), averaged over the background
    region. `xs` (R, H, W)."""
    b = xs[:, background]
    return float((b.std(0, ddof=1) / np.clip(b.mean(0), 1e-9, None)).mean())


def bias_std(xs, ref, mask):
    """Mean |bias| and mean std over realisations inside `mask`, relative to the mean reference there."""
    bias_map, std_map = xs.mean(0) - ref, xs.std(0, ddof=1)
    norm = ref[mask].mean()
    return float(np.abs(bias_map[mask]).mean() / norm), float(std_map[mask].mean() / norm)


# ---------------------------------------------------------------- a set of reconstructions -----------------------
def evaluate(images, refs, brain=None, lesions=None, background=None, extras=None, slice_ids=None):
    """Score reconstructions. Returns (per_slice: list of dicts, summary: dict).

    Per slice: the mean over realisations of each metric and its std over realisations (<name>_std_r); with more than
    one realisation also bias_brain / std_brain and bg_variability. extras: {name: (S, R) array} (e.g. kldiv,
    runtime_s), reported like the metrics. A slice without brain voxels gets no brain metrics.
    """
    images, refs = np.asarray(images, dtype=np.float64), np.asarray(refs, dtype=np.float64)
    assert images.ndim == 4 and refs.shape == (images.shape[0],) + images.shape[2:], \
        f"images {images.shape} must be (S, R, H, W) and refs (S, H, W), got refs {refs.shape}"
    assert np.isfinite(images).all(), "images contain NaN / inf"
    S, R = images.shape[:2]
    slice_ids = list(range(S)) if slice_ids is None else list(slice_ids)
    extras = {k: np.asarray(v, dtype=np.float64).reshape(S, R) for k, v in (extras or {}).items()}

    per_slice = []
    for s in range(S):
        x, ref = images[s], refs[s]
        m = brain[s] if brain is not None and brain[s].any() else None
        les = lesions[s] if lesions is not None else None
        bg = background[s] if background is not None else None
        vals = {k: [] for k in PER_REALISATION}
        for r in range(R):
            vals["psnr"].append(psnr(x[r], ref))
            vals["ssim"].append(ssim(x[r], ref))
            if m is not None:
                vals["psnr_brain"].append(psnr(x[r], ref, m))
                vals["ssim_brain"].append(ssim(x[r], ref, m))
                vals["nrmse_brain"].append(nrmse(x[r], ref, m))
            if les is not None and bg is not None and bg.any():
                vals["crc"].append(crc(x[r], ref, les, bg))
                vals["lesion_bias"].append(lesion_bias(x[r], ref, les))
        row = {"slice": slice_ids[s], "n_realisations": R}
        for k, v in list(vals.items()) + [(k, list(e[s])) for k, e in extras.items()]:
            if v:
                row[k] = float(np.mean(v))
                row[k + "_std_r"] = float(np.std(v, ddof=1)) if R > 1 else 0.0
        if R > 1:
            if m is not None:
                row["bias_brain"], row["std_brain"] = bias_std(x, ref, m)
            if bg is not None and bg.any():
                row["bg_variability"] = background_variability(x, bg)
        per_slice.append(row)

    keys = [k for k in dict.fromkeys(k for row in per_slice for k in row)
            if k not in ("slice", "n_realisations") and not k.endswith("_std_r")]
    summary = {"n_slices": S, "n_realisations": R}
    for k in keys:
        v = np.array([row[k] for row in per_slice if k in row], dtype=np.float64)
        v = v[np.isfinite(v)]
        summary[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      "median": float(np.median(v)), "n": int(len(v))}
    return per_slice, summary
