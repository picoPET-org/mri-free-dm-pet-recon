"""Simulate the data folder from the BrainWeb PET/MR phantoms (Zenodo 10.5281/zenodo.4897350).

    python scripts/simulate_data.py --brainweb <brainweb_petmr folder> --out <data folder> [--splits ...] [--device cuda]

<brainweb_petmr folder> is the unzipped brainweb_petmr.zip (subjectNN/mu.nii.gz, t1.nii.gz, sim_K/true_pet.nii.gz).
Writes <out>/clean/<split>.pt and <out>/noisy/<split>_<dose>.pt for the splits of configs/simulation.yaml (default:
all), with its seeds. Existing files are kept, so an interrupted run resumes. With --device cuda (CuPy) the seeded
splits are the paper's data; on the CPU (NumPy) the noise differs. The method is in petrecon/simulation.py.
Size: about 60 GB in total, most of it noisy sinograms (each noisy file of a test split is about 0.8 GB). Time: about
1-2 hours on one GPU (the noise step takes about 0.05 s per slice and realisation).
"""
import argparse
import os
import sys
import time

import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from petrecon.data import dose_str  # noqa: E402
from petrecon.simulation import simulate_clean, simulate_noisy  # noqa: E402


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"  wrote {path}", flush=True)


def clean_split(name, spec, brainweb, xp, ndi):
    if name == "train":
        parts, slices = [], []
        for ph in spec["phantoms"]:
            for sim in spec["sims"]:
                c, s = simulate_clean(os.path.join(brainweb, ph), sim, xp=xp, ndi=ndi)
                parts.append(c)
                slices += s
                print(f"  {ph} sim_{sim}: {len(s)} slices", flush=True)
        clean = {k: torch.cat([c[k] for c in parts]) for k in parts[0]}
    else:
        clean, slices = simulate_clean(os.path.join(brainweb, spec["phantom"]), spec["sim"], spec.get("lesions"),
                                       spec.get("lesion_seed"), xp=xp, ndi=ndi)
    clean["slice_numbers"] = torch.tensor(slices)
    return clean


def main():
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "simulation.yaml")))
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--brainweb", required=True, help="unzipped brainweb_petmr folder")
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", choices=list(cfg), default=list(cfg))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.device.startswith("cuda"):
        import cupy as xp
        import cupyx.scipy.ndimage as ndi
    else:
        import numpy as xp
        import scipy.ndimage as ndi
    for d in ("clean", "noisy"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    for name in a.splits:
        spec, t0 = cfg[name], time.time()
        print(f"{name}", flush=True)
        path = os.path.join(a.out, "clean", f"{name}.pt")
        if os.path.exists(path):
            clean = torch.load(path, map_location="cpu")
        else:
            clean = clean_split(name, spec, a.brainweb, xp, ndi)
            save(clean, path)
        for block in spec["noise"]:
            for i, dose in enumerate(block["doses"]):
                path = os.path.join(a.out, "noisy", f"{name}_{dose_str(dose)}.pt")
                if not os.path.exists(path):
                    save(simulate_noisy(clean, float(dose), spec["realisations"], block["seed"] + i, xp=xp, ndi=ndi), path)
        print(f"  {name} done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
