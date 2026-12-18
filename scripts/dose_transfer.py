"""Choose LiSch's data-fit level N_MLEM at doses without selected settings, from measured validation data only.

    python scripts/dose_transfer.py --results <results folder> --data <data folder> [--device cpu]

Reads the validation runs of experiment dose_transfer_val (<results>/experiments, scripts/run_experiment.py): the LiSch
mean of 8 at the 10 % settings with N_MLEM varied. For each run it computes the Poisson discrepancy ratio
D / E[D] of the posterior mean of every scan (20 slices x 3 realisations; written to discrepancy.csv in the run folder)
and its median rho. At 7.5 and 25 % it also runs the MLEM plug-in crossing on the same scans (written to
<results>/experiments/dose_transfer_val/mlem_crossing_dose<d>.csv). The rules are in petrecon/discrepancy.py. Prints
rho and validation brain PSNR per candidate (PSNR selects nothing), writes <results>/dose_transfer_selected.yaml and
compares the levels with configs/dose_transfer.yaml, which the test runs (experiment dose_transfer_test) use. CPU: the
ratios take a few minutes, the plug-in crossing up to half an hour.
"""
import argparse
import csv
import os
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from petrecon import discrepancy as disc  # noqa: E402
from petrecon.data import BrainWeb2D, read_slices  # noqa: E402
from petrecon.projector import get_projector  # noqa: E402
from petrecon.results import Results, method_settings  # noqa: E402

FROZEN = os.path.join(REPO, "configs", "dose_transfer.yaml")
EXPERIMENT = "dose_transfer_val"


def candidates(R, dose, reference):
    """{N_MLEM: run} of the validation runs at `dose` that differ from the reference settings in N_MLEM only."""
    out = {}
    for r in R.experiment(EXPERIMENT, split="val", method="lisch", samples=8, dose=dose):
        s = {k: v for k, v in r.settings.items() if k != "prior"}
        if {k: v for k, v in s.items() if k != "mlem_iterations"} == {k: v for k, v in reference.items()
                                                                      if k != "mlem_iterations"}:
            out[int(s["mlem_iterations"])] = r
    return dict(sorted(out.items()))


def run_ratios(run, data_dir, projector):
    """Per-scan (slice, realisation, D, E[D], ratio) of a run's posterior means; cached in discrepancy.csv."""
    path = os.path.join(run.path, "discrepancy.csv")
    if os.path.exists(path):
        return [(int(q["slice"]), int(q["realisation"]), float(q["deviance"]), float(q["expected_deviance"]),
                 float(q["ratio"])) for q in csv.DictReader(open(path))]
    rec = run.recon()
    idx = [int(i) for i in rec["indices"]]
    x = rec["images"].numpy()
    x = x.reshape(len(idx), -1, *x.shape[-2:])
    data = BrainWeb2D(data_dir, run.split, run.dose)
    rows = []
    for s, i in enumerate(idx):
        b = data[i]
        for k in range(x.shape[1]):
            d, e, rho = disc.ratios(x[s, k], b["measurements"][k].double().numpy(), float(b["contamination"][k]),
                                    b["attn_factors"][k].numpy(), projector)
            rows.append((i, k, d, e, rho))
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slice", "realisation", "deviance", "expected_deviance", "ratio"])
        w.writerows(rows)
    os.replace(path + ".tmp", path)
    return rows


def plugin_crossings(results, data_dir, dose, realisations, projector):
    """Per-scan MLEM plug-in crossings on the validation slices; cached."""
    path = os.path.join(results, "experiments", EXPERIMENT, f"mlem_crossing_dose{dose:g}.csv")
    if os.path.exists(path):
        return [int(q["crossing"]) for q in csv.DictReader(open(path))]
    data = BrainWeb2D(data_dir, "val", dose)
    rows = []
    for i in read_slices(os.path.join(REPO, "configs", "splits", "val.txt")):
        b = data[i]
        for k in range(realisations):
            c = disc.mlem_plugin_crossing(b["measurements"][k].double().numpy(), float(b["contamination"][k]),
                                          b["attn_factors"][k].numpy(), b["osem"][k].numpy(), projector)
            rows.append((i, k, c))
            print(f"  {dose:g} %, slice {i}, realisation {k}: crossing at iterate {c}", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slice", "realisation", "crossing"])
        w.writerows(rows)
    os.replace(path + ".tmp", path)
    return [c for *_, c in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    frozen = yaml.safe_load(open(FROZEN))
    ref_dose = float(frozen["reference_dose"])
    reference = method_settings("lisch", ref_dose, 16)
    R, projector = Results(a.results), get_projector(a.device)
    selected = {"reference_dose": frozen["reference_dose"], "validated": {}, "unvalidated": {}}
    for group in ("validated", "unvalidated"):
        for dk in frozen[group]:
            d = float(dk)
            runs = candidates(R, d, reference)
            if not runs:
                print(f"{d:g} %: no validation runs of {EXPERIMENT}")
                continue
            rho = {n: float(np.median([q[-1] for q in run_ratios(r, a.data, projector)])) for n, r in runs.items()}
            print(f"{d:g} %: N_MLEM, median D / E[D], validation brain PSNR")
            for n, r in runs.items():
                print(f"  {n:4d}  {rho[n]:.5f}  {r.mean('psnr_brain'):.2f}")
            selected[group][dk] = {"transfer": disc.select_level(rho), "copy": int(reference["mlem_iterations"])}
    levels = {ref_dose: int(reference["mlem_iterations"])}
    levels.update({float(dk): v["transfer"] for dk, v in selected["validated"].items()})
    mlem_its = {d: int(method_settings("mlem", d, 1)["iterations"]) for d in (2.5, 5.0, 10.0, 50.0)}
    for dk, v in selected["unvalidated"].items():
        d = float(dk)
        v["plugin"] = disc.plugin_level(plugin_crossings(a.results, a.data, d, 3, projector))
        v["countfit"] = disc.loglog_interpolate(levels, d) if len(levels) == 4 else None
        v["mlem_iterations"] = disc.loglog_interpolate(mlem_its, d)
    out = os.path.join(a.results, "dose_transfer_selected.yaml")
    yaml.safe_dump(selected, open(out, "w"), sort_keys=False)
    print(f"wrote {out}")
    differ = [(g, dk, k, v, frozen[g][dk].get(k)) for g in ("validated", "unvalidated") for dk, sel in selected[g].items()
              for k, v in sel.items() if v != frozen[g][dk].get(k)]
    for g, dk, k, v, f in differ:
        print(f"differs from configs/dose_transfer.yaml: {dk} %, {k}: {v} (configs: {f})")
    n = sum(len(v) for g in ("validated", "unvalidated") for v in selected[g].values())
    print(f"{n} levels, {len(differ)} differ from configs/dose_transfer.yaml")


if __name__ == "__main__":
    main()
