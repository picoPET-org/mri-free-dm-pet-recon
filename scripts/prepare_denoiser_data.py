"""MLEM inputs and reference targets for training the U-Net denoiser at one dose (GPU, a few minutes).

    python scripts/prepare_denoiser_data.py --data <data folder> --dose 2.5 --out <folder>

Uses clean/train.pt and noisy/train_<dose>.pt (2.5 %: thinned from noisy/train_5.pt). Writes
<out>/denoiser_data_dose<dose>.pt.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from petrecon.denoiser import prepare_denoiser_data  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--data", required=True)
p.add_argument("--dose", type=float, required=True, choices=(2.5, 5.0, 10.0, 50.0))
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda")
a = p.parse_args()
d = prepare_denoiser_data(a.data, a.dose, a.device)
n = (int((d["split"] == 0).sum()), int((d["split"] == 1).sum()))
assert n == (3366, 246), f"training / early-stopping slices {n}, expected (3366, 246)"
os.makedirs(a.out, exist_ok=True)
torch.save(d, os.path.join(a.out, f"denoiser_data_dose{a.dose:g}.pt"))
