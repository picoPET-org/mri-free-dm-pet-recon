"""Train an unconditional prior (denoising score matching, early stopping on subject54).

    python scripts/train_prior.py --data <data folder> --out <folder> [--without-unseen] [--seed 0]

--without-unseen leaves out the four unseen test subjects (05, 18, 42, 45): the recipe of prior_14subj.pt (trained
with --seed 0). Without it, all 18 subjects (prior_18subj.pt; trained without a seed). Writes <out>/prior.pt (best
held-out weights, the format scripts/reconstruct.py reads), checkpoint.pt and train.log. About 2-3 GPU hours.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from petrecon.data import UNSEEN_SUBJECTS  # noqa: E402
from petrecon.training import train_prior  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--without-unseen", action="store_true", help="leave out subjects 05, 18, 42 and 45")
p.add_argument("--seed", type=int)
p.add_argument("--device", default="cuda")
a = p.parse_args()
train_prior(a.data, a.out, exclude=UNSEEN_SUBJECTS if a.without_unseen else (), seed=a.seed, device=a.device)
