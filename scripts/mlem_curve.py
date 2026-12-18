"""MLEM noise-contrast curve of a split: every slice scored after 1, 2, ..., 300 iterations (one MLEM run).

    python scripts/mlem_curve.py --split subject05_lesion --dose 2.5 --data <data> --out <folder>

Lesion splits: *_lesion (hot lesions) and *_cold (cold lesions).

The lesion comparisons at matched noise interpolate each slice's MLEM curve (contrast recovery against background
variability) at a method's background variability. Writes <out>/mlem_curve_<split>_dose<dose>.csv: one row per
(iterations, slice) with the per-slice scores. GPU: a few minutes.
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from petrecon.classical import mlem_checkpoints  # noqa: E402
from petrecon.data import DOSES, BrainWeb2D, base_split, dose_str, read_slices  # noqa: E402
from petrecon.projector import DETECTOR_EFFICIENCY, get_projector  # noqa: E402
from petrecon.scoring import score  # noqa: E402

ITERATIONS = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", required=True)
    p.add_argument("--dose", type=float, required=True, choices=DOSES)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--slices", type=int, nargs="+")
    p.add_argument("--realisations", type=int, help="default: 3 on validation splits, else all stored")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    base = base_split(a.split)
    slices = a.slices or read_slices(os.path.join(REPO, "configs", "splits", f"{base}.txt"))
    projector, data = get_projector(a.device), BrainWeb2D(a.data, a.split, a.dose)
    R = a.realisations or (3 if base == "val" else data[0]["osem"].shape[0])  # validation: 3 realisations
    imgs, refs = {it: [] for it in ITERATIONS}, []
    for idx in slices:
        b = data[idx]
        meas = b["measurements"][:R, None].float().to(a.device)
        cont = b["contamination"][:R, None, None].float().to(a.device)
        attn = (b["attn_factors"][:R, None].float() * DETECTOR_EFFICIENCY).to(a.device)
        refs.append(b["reference"][0].numpy())
        for it, x in mlem_checkpoints(meas, projector, attn, cont, set(ITERATIONS)).items():
            imgs[it].append(x[:, 0].cpu().numpy())
    rows = []
    for it in ITERATIONS:
        per_slice, _ = score(np.stack(imgs[it]), np.stack(refs), a.split, slices, a.data)
        rows += [{"iterations": it, **r} for r in per_slice]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"mlem_curve_{a.split}_dose{dose_str(a.dose)}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
