"""Paired comparisons across slices.

The unit of analysis is the slice: inputs are per-slice values already averaged over noise realisations.

    paired_compare(a, b, ref_std_r)   one test subject: median difference, 95 % bootstrap CI, Wilcoxon p; a difference
                                      is claimed if the CI excludes 0 and |median| > ref_std_r
    holm(pvalues)                     Holm-adjusted p-values
    hierarchical_compare(groups)      several test subjects: mean over subjects of the per-subject median, two-stage
                                      bootstrap CI; claimed if the CI excludes 0 and every subject's median has the
                                      estimate's sign
    hierarchical_tost(groups, margin) several test subjects: equivalence within +-margin (90 % CI inside the margin)
    hierarchical_noninferiority(groups, margin)
                                      several test subjects: non-inferiority at -margin (one-sided 95 % lower bound
                                      above -margin)
"""
import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci_median(d, n_boot=10_000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the median of `d`, resampling slices with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    meds = np.median(d[idx], axis=1)
    return float(np.quantile(meds, alpha / 2)), float(np.quantile(meds, 1 - alpha / 2))


def paired_compare(a, b, ref_std_r=None, n_boot=10_000, seed=0):
    """Compare method A against method B on the same slices (a[i], b[i] = slice i).

    ref_std_r: across-realisation std of the reference method (B) for this metric, averaged over
    slices. A difference is claimed a difference only if the CI excludes zero AND |median difference| > ref_std_r.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and a.ndim == 1, "need paired per-slice values"
    d = a - b
    lo, hi = bootstrap_ci_median(d, n_boot=n_boot, seed=seed)
    p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    med = float(np.median(d))
    ci_excludes_zero = lo > 0 or hi < 0
    exceeds_std = ref_std_r is None or abs(med) > ref_std_r
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "median_diff": med, "ci95": [lo, hi],
            "wilcoxon_p": p, "n_a_better": int((d > 0).sum()), "ref_std_r": ref_std_r,
            "ci_excludes_zero": bool(ci_excludes_zero), "exceeds_ref_std": bool(exceeds_std),
            "claim": bool(ci_excludes_zero and exceeds_std)}


def holm(pvalues):
    """Holm step-down adjusted p-values, same order as the input."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def hierarchical_replicates(groups, n_boot=10_000, seed=0):
    """Two-stage bootstrap of theta = mean over subjects of the per-subject median.

    groups: one array per subject of per-slice values (each slice already averaged over realisations). Each replicate
    draws len(groups) subjects with replacement, then, independently for every drawn subject, its slices with
    replacement, and averages the drawn subjects' medians. Subjects weigh equally whatever their slice count."""
    g = [np.asarray(x, float) for x in groups]
    assert len(g) >= 2 and all(x.ndim == 1 and len(x) > 0 for x in g), "need >= 2 subjects with >= 1 slice each"
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), size=(n_boot, len(g)))  # stage 1: subjects
    theta = np.zeros(n_boot)
    for slot in range(len(g)):
        for k, x in enumerate(g):  # stage 2: slices of the subject drawn into this slot
            rows = np.nonzero(pick[:, slot] == k)[0]
            if rows.size:
                theta[rows] += np.median(x[rng.integers(0, len(x), size=(rows.size, len(x)))], axis=1)
    return theta / len(g)


def _boot_p(theta, beyond):
    """One-sided bootstrap p-value: (1 + #replicates at or beyond the null value) / (B + 1)."""
    return float((1 + np.count_nonzero(beyond)) / (len(theta) + 1))


def hierarchical_compare(groups, alpha=0.05, n_boot=10_000, seed=0):
    """groups = per-subject arrays of per-slice paired
    differences (a - b). Estimate = mean over subjects of the per-subject median; (1 - alpha) percentile CI from
    hierarchical_replicates. Claim iff the CI excludes 0 and every subject's median has the estimate's sign.
    p_greater / p_less: one-sided bootstrap p-values for theta > 0 / theta < 0 (Holm across doses)."""
    g = [np.asarray(x, float) for x in groups]
    med = np.array([np.median(x) for x in g])
    est = float(med.mean())
    th = hierarchical_replicates(g, n_boot=n_boot, seed=seed)
    lo, hi = (float(q) for q in np.quantile(th, [alpha / 2, 1 - alpha / 2]))
    excl = lo > 0 or hi < 0
    same = bool(est != 0 and np.all(np.sign(med) == np.sign(est)))
    return {"n_subjects": len(g), "n_slices": [int(len(x)) for x in g], "estimate": est,
            "subject_medians": med.tolist(), "ci": [lo, hi], "ci_excludes_zero": bool(excl), "same_sign": same,
            "claim": bool(excl and same), "p_greater": _boot_p(th, th <= 0), "p_less": _boot_p(th, th >= 0)}


def hierarchical_tost(groups, margin, alpha=0.05, n_boot=10_000, seed=0):
    """theta equivalent to 0 within +-margin if the (1 - 2 alpha) hierarchical
    bootstrap CI lies inside (-margin, margin). p_tost = the larger of the two one-sided bootstrap p-values (theta
    <= -margin, theta >= margin), for Holm across doses; p_tost <= alpha matches the CI rule up to ties."""
    g = [np.asarray(x, float) for x in groups]
    est = float(np.mean([np.median(x) for x in g]))
    th = hierarchical_replicates(g, n_boot=n_boot, seed=seed)
    lo, hi = (float(q) for q in np.quantile(th, [alpha, 1 - alpha]))
    return {"estimate": est, "ci90": [lo, hi], "margin": float(margin),
            "equivalent": bool(-margin < lo and hi < margin),
            "p_tost": max(_boot_p(th, th <= -margin), _boot_p(th, th >= margin))}


def hierarchical_noninferiority(groups, margin, alpha=0.05, n_boot=10_000, seed=0):
    """theta non-inferior at margin m (theta > -m) if the one-sided (1 - alpha) lower bound of the hierarchical
    bootstrap (its alpha quantile) lies above -m. p_ni = one-sided bootstrap p of theta <= -m (for Holm across doses);
    p_ni <= alpha matches the bound rule up to ties."""
    g = [np.asarray(x, float) for x in groups]
    est = float(np.mean([np.median(x) for x in g]))
    th = hierarchical_replicates(g, n_boot=n_boot, seed=seed)
    lo = float(np.quantile(th, alpha))
    return {"estimate": est, "lower": lo, "margin": float(margin), "subject_medians": [float(np.median(x)) for x in g],
            "noninferior": bool(lo > -margin), "p_ni": _boot_p(th, th <= -margin)}
