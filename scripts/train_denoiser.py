"""Train the U-Net denoiser for one dose (GPU, under an hour).

    python scripts/train_denoiser.py --data <folder>/denoiser_data_dose2.5.pt --out <weights folder>

Writes <out>/unet_dose<dose>.pt (the weights with the lowest early-stopping loss), as read by scripts/reconstruct.py.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from petrecon.denoiser import train_denoiser  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda")
a = p.parse_args()
print("saved", train_denoiser(torch.load(a.data, map_location="cpu"), a.out, a.device))
