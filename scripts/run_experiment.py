"""Run the extra runs of configs/experiments.yaml (one scripts/reconstruct.py call per run).

    python scripts/run_experiment.py --experiment k_curves --data <data> --weights <weights> --out <results>/experiments
        [--dry-run]

Experiments: k_curves, calibration_14subj, long_chain, lesion_sweep, dose_transfer_val, dose_transfer_test. Output
of each run: <out>/<experiment>/<split>/<method>[_k<samples>]_dose<dose>_<settings>/ (reconstruction.pt, scores,
run.json). Runs that are the same in method, settings, samples, dose, split and prior are run once; finished runs are
skipped. --dry-run prints the commands. GPU time: k_curves and calibration_14subj tens of hours, long_chain 3-7 h per
split and dose, lesion_sweep tens of hours, dose_transfer_val a few hours, dose_transfer_test 3-7 h per run.
"""
import argparse
import itertools
import os
import subprocess
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


DIFFUSION = ("lisch", "pet_dds")


def method_settings(method, dose, settings_from):
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "methods", f"{method}.yaml")))
    return dict((cfg["samples"][settings_from] if method in DIFFUSION else cfg["doses"])[f"{dose:g}"])


def expand(name, exp):
    """[(split, method, samples, dose, settings_from, settings_dose, overrides, prior)] without duplicates."""
    splits = exp.get("splits") or [exp["split"]]
    out, seen = [], set()
    for split in splits:
        prior = exp.get("prior") or yaml.safe_load(open(os.path.join(REPO, "configs", "priors.yaml")))["splits"][split]
        for e in exp["runs"]:
            grid = e.get("grid", {})
            combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())] if grid else [{}]
            sf = e.get("settings_from", 1)
            for dose in e["doses"]:
                sd = float(e.get("settings_dose", dose))
                for k in e.get("samples", [1]):
                    for g in combos:
                        over = {**e.get("set", {}), **g}
                        final = {**method_settings(e["method"], sd, sf), **over}
                        key = (split, e["method"], k, float(dose), prior, tuple(sorted((a, str(b)) for a, b in final.items())))
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append((split, e["method"], k, float(dose), sf, e.get("settings_dose"), over, prior))
    return out


def run_name(method, samples, dose, settings_from, settings_dose, over):
    tag = (f"from{settings_from}" if method in DIFFUSION else "") + (f"at{settings_dose:g}" if settings_dose else "")
    tag += "".join(f"_{k}{v:g}" if isinstance(v, (int, float)) else f"_{k}{v}" for k, v in sorted(over.items()))
    name = f"{method}_k{samples}" if method in DIFFUSION else method
    return f"{name}_dose{dose:g}_{tag.lstrip('_')}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "experiments.yaml")))
    p.add_argument("--experiment", required=True, choices=sorted(cfg))
    p.add_argument("--data", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    exp = cfg[a.experiment]
    runs = expand(a.experiment, exp)
    print(f"{a.experiment}: {len(runs)} runs", flush=True)
    for split, method, k, dose, sf, sd, over, prior in runs:
        out = os.path.join(a.out, a.experiment, split, run_name(method, k, dose, sf, sd, over))
        if os.path.exists(os.path.join(out, "scores.json")):
            continue
        cmd = [sys.executable, os.path.join(REPO, "scripts", "reconstruct.py"), "--method", method, "--samples", str(k),
               "--settings-from", str(sf), "--split", split, "--dose", f"{dose:g}", "--data", a.data,
               "--weights", a.weights, "--prior", prior, "--experiment", a.experiment, "--out", out]
        if sd:
            cmd += ["--settings-dose", f"{float(sd):g}"]
        if over:
            cmd += ["--set"] + [f"{kk}={vv}" for kk, vv in over.items()]
        if exp.get("realisations"):
            cmd += ["--realisations", str(exp["realisations"])]
        print(" ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
