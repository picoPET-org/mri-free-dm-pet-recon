"""Lesion contrast at matched noise.

Contrast recovery (CRC) trades off against background variability (BGV): more MLEM iterations raise both. A method is
therefore compared with MLEM at the same noise: for every slice with a scored lesion, the slice's MLEM curve (CRC
against BGV over 1 to 300 iterations, scripts/mlem_curve.py) is interpolated linearly at the method's BGV on that
slice, and Delta CRC = method CRC - interpolated MLEM CRC. Slices whose BGV lies outside the curve's range are left out.
"""
import csv

import numpy as np


def read_curve(path):
    """Rows of an MLEM curve file (scripts/mlem_curve.py), values as floats."""
    rows = []
    for q in csv.DictReader(open(path)):
        rows.append({k: (float(v) if v not in ("", None) else float("nan")) for k, v in q.items()})
    return rows


def slice_curves(rows):
    """{slice: (bgv[], crc[], crc_std_r[]) sorted by bgv} over the slices with a scored lesion."""
    per = {}
    for q in rows:
        if q.get("crc") == q.get("crc") and q.get("bg_variability") == q.get("bg_variability"):
            per.setdefault(int(q["slice"]), []).append((q["bg_variability"], q["crc"], q.get("crc_std_r", float("nan"))))
    return {i: tuple(map(list, zip(*sorted(v)))) for i, v in per.items()}


def curve_at(rows, iterations):
    """{slice: (CRC, BGV)} of MLEM after `iterations` iterations."""
    return {int(q["slice"]): (q["crc"], q["bg_variability"]) for q in rows if int(q["iterations"]) == iterations}


def curve_means(rows, keys=("bg_variability", "crc")):
    """[(iterations, {key: mean over the slices with a finite value})], in iteration order."""
    out = {}
    for q in rows:
        out.setdefault(int(q["iterations"]), []).append(q)
    means = []
    for it, qs in out.items():
        m = {}
        for k in keys:
            v = np.array([q[k] for q in qs if k in q], dtype=np.float64)
            v = v[np.isfinite(v)]
            if len(v):
                m[k] = float(v.mean())
        means.append((it, m))
    return means


def matched_delta_crc(crc, bgv, curves):
    """{slice: (Delta CRC, interpolated MLEM CRC std over realisations)} for the slices with a scored lesion whose BGV
    lies inside the slice's MLEM curve. crc, bgv: {slice: value} of the method; curves: slice_curves(...)."""
    return {i: (crc[i] - float(np.interp(bgv[i], xs, ys)), float(np.interp(bgv[i], xs, ss)))
            for i, (xs, ys, ss) in sorted(curves.items()) if i in crc and crc[i] == crc[i] and xs[0] <= bgv[i] <= xs[-1]}
