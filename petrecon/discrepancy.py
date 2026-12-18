"""Poisson discrepancy between an image and the measured sinogram, and the rules that use it to set LiSch's data-fit
level N_MLEM at a dose without selected settings (scripts/dose_transfer.py).

    deviance   D(y, q) = 2 sum_i [y_i log(y_i / q_i) - y_i + q_i]  (0 log 0 = 0),  q = A x + background
    expected   E[D](q) = sum_i e(q_i),  e(lam) = 2 (E[y log y] - lam log lam) for y ~ Poisson(lam)
    ratio      rho = D(y, q) / E[D](q): about 1 when the image explains the data down to the Poisson noise level,
               below 1 when it also fits the noise

e(lam) tends to 1 only for large lam; at the low counts of these data it is far from 1 (about 1.12 per bin at 2.5 %),
so it is tabulated exactly: sums over the Poisson distribution up to lam = 300, an asymptotic expansion above.

Rules (fixed before the test runs):
    select_level        the N_MLEM whose validation posterior mean has its median rho closest to 1; levels within
                        0.001 of the closest one count as ties and the smallest of them is taken
    plugin_level        MLEM plug-in crossing: per validation scan, the first MLEM iterate n (uniform start) whose
                        deviance falls to E[D] at its own mean, N_MLEM = n + 1 (a scan that does not cross within 300
                        iterations counts as 301); median over scans, rounded half up
    loglog_interpolate  a level interpolated linearly in log level against log dose between the neighbouring doses
                        with selected levels, rounded half up
"""
import numpy as np

_TABLE = None


def expected_deviance_table(lmin=1e-6, lmax=1e4, n=4000):
    """(lam, e(lam)) on a log grid."""
    from scipy.stats import poisson
    lam = np.logspace(np.log10(lmin), np.log10(lmax), n)
    e = np.empty_like(lam)
    for k, l in enumerate(lam):
        if l > 300:  # asymptotic expansion, error < 1e-6 here
            e[k] = 1 + 1 / (6 * l) + 1 / (6 * l * l)
            continue
        ys = np.arange(0, int(l + 12 * np.sqrt(l) + 30))
        p = poisson.pmf(ys, l)
        ylogy = np.where(ys > 0, ys * np.log(np.maximum(ys, 1)), 0.)
        e[k] = 2 * (np.sum(p * ylogy) - l * np.log(l))
    return lam, e


def _table(xp):
    global _TABLE
    if _TABLE is None:
        lam, e = expected_deviance_table()
        _TABLE = (np.log(lam), e)
    return xp.asarray(_TABLE[0]), xp.asarray(_TABLE[1])


def expected_deviance(q, xp=np):
    """E[D] of one sinogram of Poisson means q (float64; e(lam) interpolated linearly in log lam, constant outside the
    table)."""
    loglam, e = _table(xp)
    return float(xp.sum(xp.interp(xp.log(q), loglam, e)))


def deviance(y, q, xp=np):
    """D(y, q) of one sinogram (float64)."""
    return float(2 * xp.sum(xp.where(y > 0, y * xp.log(xp.maximum(y, 1e-12) / q), 0.) - y + q))


def _forward(projector, attn):
    xp = projector.xp

    def fwd(x):
        projector.multiplicative_corrections = attn
        return projector.forward(x[:, :, None].astype(xp.float32)).astype(xp.float64)

    def back(s):
        projector.multiplicative_corrections = attn
        return projector.adjoint(s.astype(xp.float32))[:, :, 0].astype(xp.float64)
    return fwd, back


def ratios(image, measurements, contamination, attn_factors, projector):
    """(D, E[D], rho) of one image (H, W) with one scan: measured sinogram (L,), background level per bin, attenuation
    factors (L,) as stored (the detector efficiency is applied here)."""
    from .projector import DETECTOR_EFFICIENCY
    xp = projector.xp
    attn = xp.asarray(np.asarray(attn_factors, np.float32) * np.float32(DETECTOR_EFFICIENCY))
    fwd, _ = _forward(projector, attn)
    y = xp.asarray(np.asarray(measurements, np.float64))
    q = fwd(xp.asarray(np.clip(np.asarray(image, np.float32), 0, None))) + float(contamination)
    d, e = deviance(y, q, xp), expected_deviance(q, xp)
    return d, e, d / e


def mlem_plugin_crossing(measurements, contamination, attn_factors, osem, projector, max_iterations=300):
    """First MLEM iterate n (0 = the uniform start at the mean OSEM activity over its support) whose deviance is at or
    below E[D] at the iterate's own mean; -1 if none up to max_iterations. Measured data only."""
    from .projector import DETECTOR_EFFICIENCY
    xp = projector.xp
    attn = xp.asarray(np.asarray(attn_factors, np.float32) * np.float32(DETECTOR_EFFICIENCY))
    fwd, back = _forward(projector, attn)
    y = xp.asarray(np.asarray(measurements, np.float64))
    b = float(contamination)
    sens = back(xp.ones_like(y))
    osem = np.asarray(osem)
    x = xp.full(osem.shape, float(osem[osem > 0.01 * osem.max()].mean()), dtype=xp.float64)
    for it in range(max_iterations + 1):
        q = fwd(x) + b
        if deviance(y, q, xp) <= expected_deviance(q, xp):
            return it
        x = x / xp.maximum(sens, 1e-9) * back(y / q)
    return -1


def plugin_level(crossings, max_iterations=300):
    """N_MLEM from per-scan crossings (mlem_plugin_crossing): median of n + 1 (max_iterations + 1 if not reached),
    rounded half up."""
    v = [c + 1 if c >= 0 else max_iterations + 1 for c in crossings]
    return int(np.floor(np.median(v) + 0.5))


def select_level(rho, tie=0.001):
    """{N_MLEM: median rho} -> the N_MLEM with rho closest to 1; within `tie` of the closest, the smallest N_MLEM."""
    best = min(abs(r - 1) for r in rho.values())
    return min(n for n, r in rho.items() if abs(r - 1) <= best + tie)


def loglog_interpolate(levels, dose):
    """{dose: level} -> level at `dose`, linear in log level against log dose between neighbouring doses, rounded half
    up."""
    d = sorted(levels)
    v = np.exp(np.interp(np.log(dose), np.log(d), np.log([levels[k] for k in d])))
    return int(np.floor(v + 0.5))
