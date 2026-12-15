"""Run methods on the test splits (all slices, all noise realisations), one scripts/reconstruct.py call per run.

    python scripts/run_tests.py --data <data> --weights <weights> --out <folder> [--splits ...] [--methods ...]
        [--doses ...] [--dry-run]

Default: the eight methods of the paper (mlem, mlem_filtered, map_rdp, unet, lisch and pet_dds with 1 and 16 samples)
x the four doses x the development and unseen-subject test sets with and without lesions. Output of each run:
<out>/<split>/<method>[_k<samples>]_dose<dose>/. Finished runs (scores.json present) are skipped; --dry-run prints the
commands, e.g. to submit them as separate cluster jobs. GPU time per split and dose: classical methods minutes, one
sample a few minutes, 16 samples 3-7 hours (80 slices x 10 realisations).
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ["dev", "dev_lesion"] + [f"subject{n}{l}" for n in ("05", "18", "42", "45") for l in ("", "_lesion")]
ARMS = [("mlem", 1), ("mlem_filtered", 1), ("map_rdp", 1), ("unet", 1), ("lisch", 1), ("lisch", 16), ("pet_dds", 1),
        ("pet_dds", 16)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=SPLITS)
    p.add_argument("--methods", nargs="+", help="e.g. mlem lisch_k16 pet_dds_k1 (default: all eight)")
    p.add_argument("--doses", nargs="+", type=float, default=[2.5, 5.0, 10.0, 50.0])
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    arms = ARMS if not a.methods else [(m.rsplit("_k", 1)[0], int(m.rsplit("_k", 1)[1])) if "_k" in m else (m, 1)
                                       for m in a.methods]
    for split in a.splits:
        for method, k in arms:
            for dose in a.doses:
                name = f"{method}_k{k}" if method in ("lisch", "pet_dds") else method
                out = os.path.join(a.out, split, f"{name}_dose{dose:g}")
                if os.path.exists(os.path.join(out, "scores.json")):
                    continue
                cmd = [sys.executable, os.path.join(REPO, "scripts", "reconstruct.py"), "--method", method,
                       "--samples", str(k), "--split", split, "--dose", f"{dose:g}", "--data", a.data,
                       "--weights", a.weights, "--out", out]
                print(" ".join(cmd), flush=True)
                if not a.dry_run:
                    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
