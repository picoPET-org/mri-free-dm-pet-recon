"""Select a method's settings for one dose on the validation split (see petrecon/tuning.py for the protocol).

    python scripts/tune.py --method lisch --samples 16 --dose 2.5 --data <data> --weights <weights> --out <folder>
    python scripts/tune.py ... --select-only          # apply the rule to the results already in <folder>

Runs every setting of configs/tuning/<method>.yaml for the dose that is not yet in the results file
<out>/<method>[_k<samples>]_dose<dose>.csv (so an interrupted search resumes), then applies the selection rule, writes
<out>/<...>_selected.yaml and compares the selected setting with configs/methods/<method>.yaml. GPU hours: MLEM and
filtered MLEM minutes; MAP-RDP about an hour; LiSch and PET-DDS with one sample 1-3 hours, with 8 samples 5-20 hours.
"""
import argparse
import csv
import os
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from petrecon.data import dose_str, read_slices  # noqa: E402
from petrecon.tuning import SELECT, TUNING_SAMPLES  # noqa: E402

SCORE_KEYS = ("psnr_brain", "ssim_brain", "runtime_s")


def load_rows(path):
    if not os.path.exists(path):
        return []
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            if k == "projection":
                continue
            r[k] = float(v) if v not in ("", None) else float("nan")
            if k in ("iterations", "mlem_iterations", "num_steps") and r[k] == r[k]:
                r[k] = int(r[k])
    return rows


def save_rows(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def same(a, b, keys):
    return all((a[k] == b[k]) if isinstance(b[k], str) else abs(float(a[k]) - float(b[k])) <= 1e-12 * max(1, abs(float(b[k])))
               for k in keys)


def run_diffusion(a, cfg, points, rows, path, k_tune):
    from petrecon.reconstruct import reconstruct_diffusion
    from petrecon.scoring import score_result
    v = cfg["validation"]
    slices = read_slices(os.path.join(REPO, "configs", "splits", "val.txt"))
    for p in points:
        if any(same(r, p, p.keys()) for r in rows):
            continue
        res = reconstruct_diffusion(a.method, {**cfg["fixed"], **p}, os.path.join(a.weights, v["prior"]), a.data,
                                    v["split"], a.dose, slices, num_samples=k_tune, num_realisations=v["realisations"],
                                    seed=v["seed"], device=a.device, progress=False)
        s = score_result(res, v["split"], a.dose, a.data)["summary"]
        rows.append({**p, **{k: s[k]["mean"] for k in SCORE_KEYS}})
        save_rows(path, rows)
        print(f"{p}: brain PSNR {s['psnr_brain']['mean']:.3f} dB, {s['runtime_s']['mean']:.1f} s", flush=True)


def run_classical(a, cfg, rows, path):
    import torch
    from petrecon.classical import gaussian_postfilter, map_rdp, mlem_checkpoints
    from petrecon.data import BrainWeb2D
    from petrecon.projector import DETECTOR_EFFICIENCY, get_projector
    from petrecon.scoring import score
    v = cfg["validation"]
    slices = read_slices(os.path.join(REPO, "configs", "splits", "val.txt"))
    projector, data = get_projector(a.device), BrainWeb2D(a.data, v["split"], a.dose)
    R = v["realisations"]
    grid = cfg["iterations"] if a.method != "map_rdp" else cfg["beta"]
    fwhms = cfg.get("fwhm_mm", [0])
    names = ["fwhm_mm", "iterations"] if a.method == "mlem_filtered" else ["iterations" if a.method == "mlem" else "beta"]
    key_of = lambda f, g: dict(zip(names, (f, g) if a.method == "mlem_filtered" else (g,)))
    todo = [(f, g) for f in fwhms for g in grid if not any(same(r, key_of(f, g), names) for r in rows)]
    if not todo:
        return
    imgs, refs = {}, []
    for idx in slices:
        b = data[idx]
        meas = b["measurements"][:R, None].float().to(a.device)
        cont = b["contamination"][:R, None, None].float().to(a.device)
        attn = (b["attn_factors"][:R, None].float() * DETECTOR_EFFICIENCY).to(a.device)
        refs.append(b["reference"][0].numpy())
        if a.method == "map_rdp":
            osem = b["osem"][:R, None].float().to(a.device)
            for _, beta in todo:
                x, _ = map_rdp(osem, meas, projector, attn, cont, float(beta), cfg["fixed"]["max_iterations"],
                               cfg["fixed"]["stop_tol"], float(cfg["fixed"]["gamma"]))
                imgs.setdefault(beta, []).append(x[:, 0].cpu().numpy())
        else:
            saved = mlem_checkpoints(meas, projector, attn, cont, set(g for _, g in todo))
            for it, x in saved.items():
                imgs.setdefault(it, []).append(x[:, 0].cpu().numpy())
        print(f"slice {idx} done", flush=True)
    for f, g in todo:
        stack = gaussian_postfilter(np.stack(imgs[g]), f)
        key = key_of(f, g)
        if not np.isfinite(stack).all():
            rows.append({**key, "psnr_brain": float("nan"), "diverged": 1})
            continue
        _, s = score(stack, np.stack(refs), v["split"], slices, a.data)
        rows.append({**key, "psnr_brain": s["psnr_brain"]["mean"], "ssim_brain": s["ssim_brain"]["mean"]})
    save_rows(path, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--method", required=True, choices=sorted(SELECT))
    p.add_argument("--samples", type=int, default=1, choices=(1, 16))
    p.add_argument("--dose", type=float, required=True, choices=(2.5, 5.0, 10.0, 50.0))
    p.add_argument("--data")
    p.add_argument("--weights")
    p.add_argument("--out", required=True)
    p.add_argument("--select-only", action="store_true")
    p.add_argument("--first", type=int, help="lisch / pet_dds: run only the first N listed settings (to split a search)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "tuning", f"{a.method}.yaml")))
    diffusion = a.method in ("lisch", "pet_dds")
    k_tune = TUNING_SAMPLES[a.samples]
    name = f"{a.method}_k{a.samples}" if diffusion else a.method
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{name}_dose{dose_str(a.dose)}.csv")
    rows = load_rows(path)
    if not a.select_only:
        if diffusion:
            pts = cfg["points"][k_tune][dose_str(a.dose)]
            run_diffusion(a, cfg, pts[:a.first] if a.first else pts, rows, path, k_tune)
            if a.first:
                return 0
        else:
            run_classical(a, cfg, rows, path)
    ok = [r for r in rows if r.get("psnr_brain") == r.get("psnr_brain") and not r.get("diverged")]
    win = SELECT[a.method](ok)
    keys = [k for k in win if k not in SCORE_KEYS and k != "diverged"]
    chosen = {k: win[k] for k in keys}
    if diffusion:
        chosen = {**chosen, **cfg["fixed"]}
    yaml.safe_dump({"method": a.method, "samples": a.samples, "dose": a.dose, "selected": chosen,
                    "validation_psnr_brain": float(win["psnr_brain"]), "settings_searched": len(ok)},
                   open(os.path.join(a.out, f"{name}_dose{dose_str(a.dose)}_selected.yaml"), "w"), sort_keys=False)
    frozen = yaml.safe_load(open(os.path.join(REPO, "configs", "methods", f"{a.method}.yaml")))
    frozen = (frozen["samples"][a.samples] if diffusion else frozen["doses"])[dose_str(a.dose)]
    differ = {k: (chosen[k], frozen.get(k)) for k in chosen if k in frozen and str(chosen[k]) != str(frozen[k])
              and not (isinstance(frozen[k], (int, float)) and abs(float(chosen[k]) - float(frozen[k])) < 1e-12)}
    with_k = f" with {k_tune} samples per realisation" if diffusion and k_tune > 1 else ""
    print(f"{name}, {a.dose:g} %: selected {chosen} (validation brain PSNR {win['psnr_brain']:.3f} dB{with_k}, "
          f"{len(ok)} settings)" + (" -- same as configs/methods" if not differ else f" -- DIFFERS from configs/methods: {differ}"))
    return 0 if not differ else 1


if __name__ == "__main__":
    sys.exit(main())
