"""Reconstruct a split with one method and score it.

    python scripts/reconstruct.py --method lisch --samples 16 --split subject05 --dose 2.5 \
        --data <data folder> --weights <weights folder> --out <output folder> [--slices 0 1 2] [--realisations 10]

Methods: mlem, mlem_filtered, map_rdp, unet, lisch, pet_dds (settings per dose in configs/methods/<method>.yaml;
lisch and pet_dds also per number of samples, --samples 1 or 16). The diffusion methods use the prior that
configs/priors.yaml assigns to the split. For other runs (scripts/run_experiment.py): --settings-from 1 / 16 takes the
diffusion settings of one sample / the mean of 16 with any --samples, --settings-dose the settings selected at another
dose (needed at 7.5 and 25 %, which have none), --set key=value overrides a setting, --prior another prior file.
Default slices: configs/splits/<split>.txt (all slices of the test sets, 20 validation slices); default realisations:
all stored (10 on the test sets, 5 on validation).

Writes to --out: reconstruction.pt (images, reference, slices, ...), scores.csv / scores.json (per slice / summary) and
osem_scores.csv / osem_scores.json (the stored OSEM of the same slices), run.json (command line and settings).
"""
import argparse
import json
import os
import subprocess
import sys

import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from petrecon.data import DOSES, EXTRA_DOSES, base_split, dose_str, read_slices  # noqa: E402
from petrecon.reconstruct import CLASSICAL, DIFFUSION, reconstruct_classical, reconstruct_diffusion  # noqa: E402
from petrecon.scoring import score_result, write_scores  # noqa: E402


def settings_for(method, dose, samples):
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "methods", f"{method}.yaml")))
    table = cfg["samples"][samples] if method in DIFFUSION else cfg["doses"]
    return dict(table[dose_str(dose)])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--method", required=True, choices=CLASSICAL + DIFFUSION)
    p.add_argument("--samples", type=int, default=1, help="lisch / pet_dds: samples per realisation (1 or 16)")
    p.add_argument("--split", required=True)
    p.add_argument("--dose", type=float, required=True, choices=DOSES + EXTRA_DOSES)
    p.add_argument("--data", required=True, help="data folder (clean/, noisy/)")
    p.add_argument("--weights", required=True, help="folder with the prior and U-Net files")
    p.add_argument("--out", required=True)
    p.add_argument("--slices", type=int, nargs="+", help="slice indices (default: configs/splits/<split>.txt)")
    p.add_argument("--realisations", type=int, help="noise realisations per slice (default: all stored)")
    p.add_argument("--settings-from", type=int, choices=(1, 16), help="lisch / pet_dds: settings of K = 1 or 16 "
                   "(default: --samples, which must then be 1 or 16)")
    p.add_argument("--settings-dose", type=float, choices=DOSES, help="use the settings selected at this dose "
                   "(default: --dose)")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override settings")
    p.add_argument("--prior", help="prior file in --weights (default: configs/priors.yaml)")
    p.add_argument("--experiment", help="label stored in run.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    slices = a.slices or read_slices(os.path.join(REPO, "configs", "splits", f"{base_split(a.split)}.txt"))
    settings_from = a.settings_from or (a.samples if a.method in DIFFUSION else 1)
    assert settings_from in (1, 16), "--samples other than 1 or 16 needs --settings-from"
    settings_dose = a.settings_dose or a.dose
    assert settings_dose in DOSES, f"no settings were selected at {a.dose:g} %: give --settings-dose"
    settings = settings_for(a.method, settings_dose, settings_from)
    for kv in a.set:
        k, v = kv.split("=", 1)
        assert k in settings, f"unknown setting {k} (settings: {sorted(settings)})"
        settings[k] = type(settings[k])(v) if not isinstance(settings[k], bool) else v.lower() == "true"
    os.makedirs(a.out, exist_ok=True)
    prior = None
    if a.method in DIFFUSION:
        prior = a.prior or yaml.safe_load(open(os.path.join(REPO, "configs", "priors.yaml")))["splits"][a.split]
        settings["prior"] = prior
        result = reconstruct_diffusion(a.method, settings, os.path.join(a.weights, prior), a.data, a.split, a.dose,
                                       slices, num_samples=a.samples, num_realisations=a.realisations, seed=a.seed,
                                       device=a.device)
    else:
        denoiser = None
        if a.method == "unet":
            from petrecon.denoiser import load_denoiser
            denoiser, meta = load_denoiser(os.path.join(a.weights, settings["weights"]), a.device)
            assert (float(meta["dose"]), int(meta["num_iterations"])) == (settings_dose, settings["iterations"]), meta
        result = reconstruct_classical(a.method, settings, a.data, a.split, a.dose, slices, a.realisations, a.device,
                                       denoiser)
    result.update({"split": a.split, "dose": a.dose})
    torch.save(result, os.path.join(a.out, "reconstruction.pt"))
    scores = score_result(result, a.split, a.dose, a.data)
    meta = {"method": result["method"], "samples": a.samples, "split": a.split, "dose": a.dose, "slices": slices}
    write_scores(scores["per_slice"], scores["summary"], os.path.join(a.out, "scores.csv"),
                 os.path.join(a.out, "scores.json"), meta)
    write_scores(scores["per_slice_osem"], scores["summary_osem"], os.path.join(a.out, "osem_scores.csv"),
                 os.path.join(a.out, "osem_scores.json"), {**meta, "method": "OSEM (stored, 1 iteration, 34 subsets)"})
    try:
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    json.dump({"method": a.method, "samples": a.samples, "settings_from": settings_from, "settings_dose": settings_dose,
               "split": a.split, "dose": a.dose, "prior": prior, "realisations": int(result["images"].shape[1]), "seed": a.seed,
               "experiment": a.experiment, "settings": settings, "argv": sys.argv, "commit": commit,
               "gpu": result["gpu"], "torch": torch.__version__}, open(os.path.join(a.out, "run.json"), "w"), indent=2)
    s = scores["summary"]
    print(f"{result['method']} (K = {a.samples}), {a.split}, {a.dose:g} %: brain PSNR {s['psnr_brain']['mean']:.2f} dB, "
          f"brain SSIM {s['ssim_brain']['mean']:.3f} ({s['n_slices']} slices x {s['n_realisations']} realisations)")


if __name__ == "__main__":
    main()
