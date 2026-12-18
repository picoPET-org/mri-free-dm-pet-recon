"""Rebuild the main-text tables, figures and quoted numbers of the paper from the runs.

    python scripts/paper_results.py --results <results folder> --data <data folder> --out <output folder>

<results> holds the outputs of the run scripts (petrecon/results.py): tests/ (scripts/run_tests.py), experiments/
(scripts/run_experiment.py: k_curves, calibration_14subj, long_chain, lesion_sweep, dose_transfer_test), curves/
(scripts/mlem_curve.py on dev_lesion, val_lesion and the unseen subjects' hot- and cold-lesion sets) and tuning/
(scripts/tune.py for mlem). Writes to <out>:

    table_unseen_subjects.csv / .md   brain-mask PSNR, SSIM, NRMSE on the four unseen subjects; PSNR gain over MLEM
    table_lesions.csv / .md           unseen subjects: hot-lesion CRC / BGV; matched-noise contrast tests L1-L3 (hot)
                                      and C1-C3 (cold)
    table_dose_transfer.csv / .md     LiSch mean of 16 with the data-fit level chosen by discrepancy at 2.5, 5, 50 %
                                      (development test set) against copying the 10 % level, the selected settings, MLEM
    table_unvalidated_doses.csv / .md the same at 7.5 and 25 % against the MLEM plug-in crossing and the log-log fit
    fig_posterior_mean.pdf            validation brain PSNR against the number of samples K
    fig_qualitative.pdf               one development slice at 2.5 and 50 %
    fig_lesion.pdf                    lesion contrast and noise (development lesion set; validation sweep)
    fig_coverage.pdf                  calibrated intervals on the unseen subjects' lesion slices
    numbers.csv                       numbers quoted in the text (name, value, description)

Statistics (seeded, 10,000 bootstrap resamples): development subject = one subject, median paired difference over
slices; unseen subjects = mean over the four subjects of the per-subject median, two-stage bootstrap CI, claim if the
CI excludes 0 and all four subject medians share its sign. CPU only, about 15 minutes.
"""
import argparse
import csv
import os
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from petrecon import uncertainty as unc  # noqa: E402
from petrecon.lesions import curve_at, curve_means, matched_delta_crc, slice_curves  # noqa: E402
from petrecon.masks import brain_masks, lesion_rois_in_brain  # noqa: E402
from petrecon.metrics import crc as crc_of, psnr as psnr_of  # noqa: E402
from petrecon.results import Results, method_settings, same_settings  # noqa: E402
from petrecon.stats import (hierarchical_compare, hierarchical_noninferiority, hierarchical_tost, holm,  # noqa: E402
                            paired_compare)

DOSES = (2.5, 5.0, 10.0, 50.0)
LESION_DOSES = (2.5, 5.0, 10.0)
UNSEEN = ("subject05", "subject18", "subject42", "subject45")
# arm -> (method, samples); "pet_dds16_t50": PET-DDS mean of 16 with T = 50 (experiment long_chain)
ARMS = {"mlem": ("mlem", 1), "mlem_filtered": ("mlem_filtered", 1), "map_rdp": ("map_rdp", 1), "unet": ("unet", 1),
        "lisch1": ("lisch", 1), "lisch16": ("lisch", 16), "pet_dds1": ("pet_dds", 1), "pet_dds16": ("pet_dds", 16)}
LABEL = {"mlem": "MLEM", "mlem_filtered": "Filtered MLEM", "map_rdp": "MAP-RDP", "unet": "U-Net",
         "lisch1": "LiSch (K=1)", "lisch16": "LiSch (K=16)", "pet_dds1": "PET-DDS (K=1)", "pet_dds16": "PET-DDS (K=16)"}
NAME = {"map_rdp": "MAP-RDP", "unet": "U-Net", "lisch16": "LiSch", "pet_dds16": "PET-DDS"}
# colours (hue = family; validated for colour-vision deficiency) and markers
COL = {"mlem": "#8A8A8A", "mlem_filtered": "#8A8A8A", "map_rdp": "#0E7556", "unet": "#BD27A2", "lisch1": "#EC6A26",
       "lisch16": "#EC6A26", "pet_dds1": "#257DE0", "pet_dds16": "#257DE0"}
DOSE_COL = {2.5: "#EC4647", 5.0: "#D99400", 10.0: "#008A17", 50.0: "#257DE0"}
MARK = {"mlem": "o", "mlem_filtered": "D", "map_rdp": "s", "unet": "P", "lisch1": "^", "lisch16": "^", "pet_dds1": "v",
        "pet_dds16": "v"}
SINGLE = ("lisch1", "pet_dds1")
EQUIVALENCE_MARGIN = 0.05  # Delta CRC, hypothesis L2
NONINFERIORITY_MARGIN = 0.05  # Delta CRC, hypothesis C2
TRANSFER = yaml.safe_load(open(os.path.join(REPO, "configs", "dose_transfer.yaml")))  # chosen data-fit levels


def fmt(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


def signed(v, nd=2):
    return f"{v:+.{nd}f}"


class Numbers:
    def __init__(self):
        self.rows = []

    def add(self, name, value, description):
        self.rows.append((name, value, description))

    def write(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "value", "description"])
            w.writerows(self.rows)


def write_table(base, header, rows):
    with open(base + ".csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(base + ".md", "w").write("\n".join(lines) + "\n")


def paired(ra, rb, key):
    """Per-slice differences a - b over the slices where both have a value."""
    va, vb = ra.per_slice(key), rb.per_slice(key)
    ids = sorted(i for i in set(va) & set(vb) if va[i] == va[i] and vb[i] == vb[i])
    return np.array([va[i] - vb[i] for i in ids])


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#637080", "axes.labelcolor": "#202832",
                         "text.color": "#202832", "xtick.color": "#414B58", "ytick.color": "#414B58", "axes.grid": True,
                         "axes.axisbelow": True, "grid.color": "#E3E8EF", "grid.linewidth": 0.55,
                         "lines.linewidth": 1.5, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
    return plt


def axial(img):
    """Stored slice -> image in radiological orientation (rows: anterior at the top; patient's right on the left)."""
    a = np.asarray(img)[:, ::-1].T
    return a[:, ::-1]


# ---------------------------------------------------------------- unseen subjects: image accuracy ------------------
ABS_METS = [("psnr", "PSNR", 2), ("ssim", "SSIM", 3), ("nrmse", "NRMSE", 3)]


def table_unseen(R, num, out):
    runs = {(a, d): [R.test(s, *ARMS[a][:1], d, ARMS[a][1]) for s in UNSEEN] for a in ARMS for d in DOSES}
    runs = {k: v for k, v in runs.items() if all(v)}
    val = {}
    for key, rs in runs.items():
        v = {k: [] for k, *_ in ABS_METS}
        for r in rs:
            scores = [r.per_slice(f"{k}_brain") for k, *_ in ABS_METS]
            valid = [{i for i, x in s.items() if np.isfinite(x)} for s in scores]
            assert valid[0] and valid[0] == valid[1] == valid[2], r
            for (k, *_), s in zip(ABS_METS, scores):
                v[k].extend(s[i] for i in sorted(valid[0]))
        val[key] = {k: (float(np.mean(x)), float(np.std(x, ddof=1))) for k, x in v.items()}
    gain = {}
    for a in ARMS:
        for d in DOSES:
            if a != "mlem" and (a, d) in runs and ("mlem", d) in runs:
                gain[(a, d)] = hierarchical_compare([paired(ra, rb, "psnr_brain")
                                                     for ra, rb in zip(runs[(a, d)], runs[("mlem", d)])])
    header = ["Method", "Dose (%)", "PSNR (dB)", "SSIM", "NRMSE", "PSNR - MLEM (dB)", "95 % CI", "Claim",
              "PSNR std over slices", "SSIM std", "NRMSE std"]
    rows = []
    for a in ARMS:
        for d in DOSES:
            if (a, d) not in val:
                continue
            v, q = val[(a, d)], gain.get((a, d))
            rows.append([LABEL[a], f"{d:g}"] + [f"{v[k][0]:.{nd}f}" for k, _, nd in ABS_METS]
                        + ([signed(q["estimate"]), f"[{signed(q['ci'][0])}, {signed(q['ci'][1])}]",
                            "yes" if q["claim"] else "no"] if q else ["", "", ""])
                        + [f"{v[k][1]:.{nd}f}" for k, _, nd in ABS_METS])
    write_table(os.path.join(out, "table_unseen_subjects"), header, rows)
    for a in ("lisch16", "pet_dds16"):
        est = [round(gain[(a, d)]["estimate"], 2) for d in DOSES if (a, d) in gain]
        if est:
            num.add(f"unseen_{a}_minus_mlem_psnr_range", f"{signed(min(est))} to {signed(max(est))}",
                    f"{LABEL[a]} - MLEM, brain PSNR (dB) on the unseen subjects, range over doses")
    return val, gain


# ---------------------------------------------------------------- unseen subjects: lesions -------------------------
def table_lesions(R, num, out):
    val = {}
    for a in ("mlem", "unet", "lisch16", "pet_dds16"):
        for d in DOSES:
            pairs = []
            for s in UNSEEN:
                if a == "mlem":
                    rows = R.curve(f"{s}_lesion", d)
                    if not rows:
                        break
                    pairs += list(curve_at(rows, method_settings("mlem", d, 1)["iterations"]).values())
                else:
                    r = R.test(f"{s}_lesion", ARMS[a][0], d, ARMS[a][1])
                    if r is None:
                        break
                    c, b = r.per_slice("crc"), r.per_slice("bg_variability")
                    pairs += [(c[i], b.get(i, float("nan"))) for i in sorted(c)]
            else:
                pairs = [(x, y) for x, y in pairs if x == x and y == y]
                val[(a, d)] = (float(np.mean([x for x, _ in pairs])), float(np.mean([y for _, y in pairs])), len(pairs))
    tests, cold = lesion_tests(R), cold_lesion_tests(R)
    header = ["Method / test", "Dose (%)", "CRC", "BGV", "Slices with a scored lesion", "Estimate", "CI", "p (Holm over doses)",
              "Holds"]
    rows = [[LABEL[a], f"{d:g}", f"{v[0]:.3f}", f"{v[1]:.3f}", str(v[2]), "", "", "", ""]
            for a in ("mlem", "unet", "lisch16", "pet_dds16") for d in DOSES for v in [val.get((a, d))] if v]
    text = {"L1": "L1: PET-DDS (K=16) - MLEM, Delta CRC < 0", "L2": "L2: LiSch (K=16) - MLEM, Delta CRC within +-0.05",
            "L3": "L3: LiSch (K=16) - PET-DDS (K=16), Delta CRC > 0"}
    for h, res in tests.items():
        for d, q in res:
            ci = q["ci90"] if h == "L2" else q["ci"]
            rows.append([text[h], f"{d:g}", "", "", "", signed(q["estimate"], 3), f"[{signed(ci[0], 3)}, {signed(ci[1], 3)}]",
                         f"{q['p_holm']:.1e}", "yes" if q["holds"] else "no"])
    text = {"C1": "C1 (cold): PET-DDS (K=16) - MLEM, Delta CRC < 0",
            "C2": f"C2 (cold): LiSch (K=16) - MLEM, Delta CRC > -{NONINFERIORITY_MARGIN:g}",
            "C3": "C3 (cold): LiSch (K=16) - PET-DDS (K=16), Delta CRC > 0"}
    for h, res in cold.items():
        for d, q in res:
            ci = (f"one-sided lower {signed(q['lower'], 3)}" if h == "C2"
                  else f"[{signed(q['ci'][0], 3)}, {signed(q['ci'][1], 3)}]")
            rows.append([text[h], f"{d:g}", "", "", "", signed(q["estimate"], 3), ci, f"{q['p_holm']:.1e}",
                         "yes" if q["holds"] else "no"])
        if res:
            num.add(f"unseen_cold_{h}_doses_holding", f"{sum(q['holds'] for _, q in res)} of {len(res)}",
                    f"cold lesions, {text[h]}: doses at which the test holds (Holm over doses)")
    if cold["C1"]:
        est = [q["estimate"] for _, q in cold["C1"]]
        num.add("unseen_cold_pet_dds16_minus_mlem_dcrc_range", f"{signed(min(est), 3)} to {signed(max(est), 3)}",
                "cold lesions: PET-DDS (K=16) - MLEM Delta CRC at matched noise, range over 2.5-10 %")
    write_table(os.path.join(out, "table_lesions"), header, rows)
    return val, tests


def lesion_tests(R):
    """Matched-noise Delta CRC on the unseen subjects' lesion sets: L1 PET-DDS < 0, L2 LiSch within +-0.05,
    L3 LiSch - PET-DDS > 0; Holm over the doses within each hypothesis."""
    res = {"L1": [], "L2": [], "L3": []}
    for d in DOSES:
        curves = {s: R.curve(f"{s}_lesion", d) for s in UNSEEN}
        runs = {(s, a): R.test(f"{s}_lesion", ARMS[a][0], d, 16) for s in UNSEEN for a in ("lisch16", "pet_dds16")}
        if not all(curves.values()) or not all(runs.values()):
            continue
        dl, dd, diff = [], [], []
        for s in UNSEEN:
            cur = slice_curves(curves[s])
            ml = matched(runs[(s, "lisch16")], cur)
            md = matched(runs[(s, "pet_dds16")], cur)
            dl.append(np.array([v[0] for v in ml.values()]))
            dd.append(np.array([v[0] for v in md.values()]))
            diff.append(np.array([ml[i][0] - md[i][0] for i in sorted(set(ml) & set(md))]))
        h1, h3 = hierarchical_compare(dd), hierarchical_compare(diff)
        h2 = hierarchical_tost(dl, EQUIVALENCE_MARGIN)
        h2["subject_medians"] = [float(np.median(x)) for x in dl]
        res["L1"].append((d, {**h1, "p": h1["p_less"]}))
        res["L2"].append((d, {**h2, "p": h2["p_tost"]}))
        res["L3"].append((d, {**h3, "p": h3["p_greater"]}))
    for rows in res.values():
        for (_, q), p in zip(rows, holm([q["p"] for _, q in rows]) if rows else []):
            q["p_holm"], q["holds"] = p, p < 0.05
    return res


def cold_lesion_tests(R):
    """Matched-noise Delta CRC on the unseen subjects' cold-lesion sets (MLEM curves of the cold sets): C1 PET-DDS < 0,
    C2 LiSch non-inferior to MLEM at -0.05, C3 LiSch - PET-DDS > 0; Holm over the doses within each hypothesis."""
    res = {"C1": [], "C2": [], "C3": []}
    for d in LESION_DOSES:
        curves = {s: R.curve(f"{s}_cold", d) for s in UNSEEN}
        runs = {(s, a): R.test(f"{s}_cold", ARMS[a][0], d, 16) for s in UNSEEN for a in ("lisch16", "pet_dds16")}
        if not all(curves.values()) or not all(runs.values()):
            continue
        dl, dd, diff = [], [], []
        for s in UNSEEN:
            cur = slice_curves(curves[s])
            ml = matched(runs[(s, "lisch16")], cur)
            md = matched(runs[(s, "pet_dds16")], cur)
            dl.append(np.array([v[0] for v in ml.values()]))
            dd.append(np.array([v[0] for v in md.values()]))
            diff.append(np.array([ml[i][0] - md[i][0] for i in sorted(set(ml) & set(md))]))
        c1, c3 = hierarchical_compare(dd), hierarchical_compare(diff)
        c2 = hierarchical_noninferiority(dl, NONINFERIORITY_MARGIN)
        res["C1"].append((d, {**c1, "p": c1["p_less"]}))
        res["C2"].append((d, {**c2, "p": c2["p_ni"]}))
        res["C3"].append((d, {**c3, "p": c3["p_greater"]}))
    for rows in res.values():
        for (_, q), p in zip(rows, holm([q["p"] for _, q in rows]) if rows else []):
            q["p_holm"], q["holds"] = p, p < 0.05
    return res


def matched(run, cur):
    return matched_delta_crc(run.per_slice("crc"), run.per_slice("bg_variability"), cur)


# ---------------------------------------------------------------- dose transfer -------------------------------------
def transfer_run(R, dose, mlem_iterations):
    """Development-set LiSch mean of 16 at the 10 % settings with this N_MLEM (experiment dose_transfer_test, or the test
    run where that is the selected setting) or None."""
    want = {**method_settings("lisch", TRANSFER["reference_dose"], 16), "mlem_iterations": int(mlem_iterations)}
    runs = R.experiment("dose_transfer_test", split="dev", method="lisch", samples=16, dose=dose, settings=want)
    if runs:
        return runs[-1]
    t = R.test("dev", "lisch", dose, 16) if dose in DOSES else None
    return t if t is not None and same_settings(t, want) else None


def dev_compare(rows):
    """rows: (key, run_a, run_b). Median paired brain-PSNR difference a - b over the development slices, 95 % bootstrap
    CI, Wilcoxon p with Holm over the rows; a claim needs the CI to exclude 0, |median| > b's across-realisation std
    and p_Holm < 0.05. {key: (result, 'gain' | 'loss' | 'no claim')}."""
    res = []
    for key, a, b in rows:
        va, vb = a.per_slice("psnr_brain"), b.per_slice("psnr_brain")
        ids = sorted(set(va) & set(vb))
        std_b = float(np.mean(list(b.per_slice("psnr_brain_std_r").values())))
        res.append(paired_compare([va[i] for i in ids], [vb[i] for i in ids], ref_std_r=std_b))
    out = {}
    for (key, *_), q, p in zip(rows, res, holm([q["wilcoxon_p"] for q in res]) if res else []):
        sig = q["ci_excludes_zero"] and q["exceeds_ref_std"] and p < 0.05
        out[key] = (q, ("gain" if q["median_diff"] > 0 else "loss") if sig else "no claim")
    return out


def diff_cell(q, verdict):
    return (f"{signed(q['median_diff'])}{'*' if verdict != 'no claim' else ''} "
            f"[{signed(q['ci95'][0])}, {signed(q['ci95'][1])}]")


def table_dose_transfer(R, num, out):
    """Validated doses: transfer (N_MLEM by discrepancy) vs. copying the 10 % level (Holm over the doses), and vs. the
    selected setting and MLEM (reported; Holm over those rows)."""
    arms = {}
    for dk, lv in TRANSFER["validated"].items():
        d = float(dk)
        t, c = transfer_run(R, d, lv["transfer"]), transfer_run(R, d, lv["copy"])
        tuned, ml = R.test("dev", "lisch", d, 16), R.test("dev", "mlem", d)
        if t and c:
            arms[d] = (t, c, tuned, ml)
    crit = dev_compare([((d, "copy"), t, c) for d, (t, c, _, _) in sorted(arms.items())])
    ctx = dev_compare([((d, "tuned"), t, tu) for d, (t, _, tu, _) in sorted(arms.items()) if tu and tu.path != t.path]
                      + [((d, "mlem"), t, ml) for d, (t, _, _, ml) in sorted(arms.items()) if ml])
    res = {**crit, **ctx}
    header = ["Dose (%)", "N_MLEM transfer", "N_MLEM copy", "Selected setting (N_MLEM, T)", "Brain PSNR transfer",
              "Brain PSNR copy", "Brain PSNR selected setting", "Brain PSNR MLEM", "Transfer - copy",
              "Transfer - selected setting", "Transfer - MLEM"]
    rows = []
    for d, (t, c, tu, ml) in sorted(arms.items()):
        same = tu is not None and tu.path == t.path
        rows.append([f"{d:g}", t.settings["mlem_iterations"], c.settings["mlem_iterations"],
                     f"{tu.settings['mlem_iterations']}, T={tu.settings['num_steps']}" if tu else "--",
                     fmt(t.mean("psnr_brain")), fmt(c.mean("psnr_brain")),
                     (fmt(tu.mean("psnr_brain")) + (" (= transfer)" if same else "")) if tu else "--",
                     fmt(ml.mean("psnr_brain")) if ml else "--"]
                    + [diff_cell(*res[(d, w)]) if (d, w) in res else "--" for w in ("copy", "tuned", "mlem")])
        num.add(f"transfer_{d:g}_n_mlem", str(t.settings["mlem_iterations"]), f"{d:g} %: N_MLEM chosen by discrepancy")
        num.add(f"transfer_{d:g}_copy_n_mlem", str(c.settings["mlem_iterations"]), f"{d:g} %: N_MLEM of the 10 % setting")
        num.add(f"transfer_{d:g}_num_steps", str(t.settings["num_steps"]), f"{d:g} %: T of the 10 % setting")
        num.add(f"transfer_{d:g}_minus_copy_mean", signed(t.mean("psnr_brain") - c.mean("psnr_brain")),
                f"{d:g} %: transfer - copy, difference of the mean brain PSNR (dB)")
        for w, name in (("copy", "copying the 10 % level"), ("tuned", "the selected setting"), ("mlem", "MLEM")):
            if (d, w) in res:
                q, v = res[(d, w)]
                num.add(f"transfer_{d:g}_minus_{w}_median", signed(q["median_diff"]),
                        f"{d:g} %: transfer - {name}, median paired brain PSNR difference (dB)")
                num.add(f"transfer_{d:g}_minus_{w}_ci", f"[{signed(q['ci95'][0])}, {signed(q['ci95'][1])}]",
                        f"{d:g} %: transfer - {name}, 95 % bootstrap CI")
                num.add(f"transfer_{d:g}_minus_{w}_verdict", v, f"{d:g} %: transfer - {name}, claim (Holm)")
    num.add("transfer_doses_gain_vs_copy", str(sum(v == "gain" for q, v in crit.values())),
            "validated doses at which transfer gains over copying the 10 % level")
    write_table(os.path.join(out, "table_dose_transfer"), header, rows)


def table_unvalidated_doses(R, num, out):
    """7.5 and 25 %: transfer vs. the MLEM plug-in crossing and the log-log fit (Holm over these rows); vs. copying the
    10 % level and MLEM reported (Holm over those rows). Rows where a rule picks the transfer level are ties (no test)."""
    rules = [("transfer", "discrepancy of the posterior mean (transfer)"), ("plugin", "MLEM plug-in discrepancy crossing"),
             ("countfit", "log-log interpolation of the chosen levels"), ("copy", "copy of the 10 % level")]
    runs, crit, ctx = {}, [], []
    for dk, lv in TRANSFER["unvalidated"].items():
        d = float(dk)
        for rule, _ in rules:
            runs[(d, rule)] = transfer_run(R, d, lv[rule])
        ml = R.experiment("dose_transfer_test", split="dev", method="mlem", dose=d,
                          settings={"iterations": lv["mlem_iterations"]})
        runs[(d, "mlem")] = ml[-1] if ml else None
        t = runs[(d, "transfer")]
        if t is None:
            continue
        for rule in ("plugin", "countfit", "copy", "mlem"):
            b = runs[(d, rule)]
            if b is not None and (rule == "mlem" or lv[rule] != lv["transfer"]):
                (crit if rule in ("plugin", "countfit") else ctx).append(((d, rule), t, b))
    res = {**dev_compare(crit), **dev_compare(ctx)}
    doses = [float(dk) for dk in TRANSFER["unvalidated"]]
    header = ["Choice of N_MLEM"] + [f"{h} ({d:g} %)" for d in doses for h in ("N_MLEM", "Brain PSNR")]
    rows = []
    for rule, name in rules:
        row = [name]
        for d in doses:
            n, r = TRANSFER["unvalidated"][f"{d:g}"][rule], runs[(d, rule)]
            same = rule != "transfer" and n == TRANSFER["unvalidated"][f"{d:g}"]["transfer"]
            row += [n, "= transfer" if same else fmt(r.mean("psnr_brain")) if r else "--"]
            if r is not None and not same:
                num.add(f"unvalidated_{d:g}_{rule}_psnr", fmt(r.mean("psnr_brain")), f"{d:g} %: {name}, mean brain PSNR (dB)")
            num.add(f"unvalidated_{d:g}_{rule}_n_mlem", str(n), f"{d:g} %: {name}, N_MLEM")
        rows.append(row)
    for rule, name in (("plugin", "Transfer - MLEM plug-in"), ("countfit", "Transfer - log-log fit"),
                       ("copy", "Transfer - copy"), ("mlem", "Transfer - MLEM")):
        row = [name + " (median paired difference, 95 % CI)"]
        for d in doses:
            row += [diff_cell(*res[(d, rule)]) if (d, rule) in res else "--", ""]
            if (d, rule) in res:
                q, v = res[(d, rule)]
                num.add(f"unvalidated_{d:g}_transfer_minus_{rule}_median", signed(q["median_diff"]),
                        f"{d:g} %: {name}, median paired brain PSNR difference (dB)")
                num.add(f"unvalidated_{d:g}_transfer_minus_{rule}_ci", f"[{signed(q['ci95'][0])}, {signed(q['ci95'][1])}]",
                        f"{d:g} %: {name}, 95 % bootstrap CI")
                num.add(f"unvalidated_{d:g}_transfer_minus_{rule}_verdict", v, f"{d:g} %: {name}, claim (Holm)")
        rows.append(row)
    for d in doses:
        num.add(f"unvalidated_{d:g}_mlem_iterations", str(TRANSFER["unvalidated"][f"{d:g}"]["mlem_iterations"]),
                f"{d:g} %: MLEM iterations (log-log interpolated between the selected iterations)")
    write_table(os.path.join(out, "table_unvalidated_doses"), header, rows)


# ---------------------------------------------------------------- K curves ------------------------------------------
def k_curves(R, family):
    """{(sampler, dose, K): validation brain PSNR} at the settings selected for K = family (1 or 16)."""
    out = {}
    for d in DOSES:
        for name, method in (("LiSch", "lisch"), ("PET-DDS", "pet_dds")):
            for r in R.experiment("k_curves", method=method, dose=d, settings=method_settings(method, d, family)):
                if r.samples in (1, 4, 8, 16):
                    out[(name, d, r.samples)] = r.mean("psnr_brain")
    return out


def fig_posterior_mean(R, curves, plt, out):
    from matplotlib.lines import Line2D
    mlem = {d: R.tuned_validation_psnr("mlem", d) for d in DOSES}
    colors = DOSE_COL
    styles = [("LiSch", "-", "o"), ("PET-DDS", "--", "D")]
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.38), sharey=True)
    for ax, setting, title in zip(axs, (1, 16), ("(a) Single-sample settings", "(b) Posterior-mean settings")):
        ax.axhline(0, color="#586576", lw=1, ls=":")
        for d in DOSES:
            for name, ls, marker in styles:
                points = [(k, y - mlem[d]) for (n, dose, k), y in curves[setting].items()
                          if n == name and dose == d and d in mlem]
                if points:
                    k, y = zip(*sorted(points))
                    ax.plot(k, y, ls=ls, marker=marker, ms=4, color=colors[d],
                            mfc=colors[d] if name == "LiSch" else "white")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16], ["1", "4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlabel(r"Posterior samples $K$")
        ax.set_title(title, loc="left", fontweight="bold")
    axs[0].set_ylabel("Brain-mask PSNR gain (dB)")
    handles = [Line2D([], [], color=colors[d], lw=2, label=f"{d:g}%") for d in DOSES]
    handles += [Line2D([], [], color="#414B58", ls=ls, marker=marker, ms=4, mfc="white" if name == "PET-DDS" else "#414B58",
                       label=name) for name, ls, marker in styles]
    handles.append(Line2D([], [], color="#586576", ls=":", label="Tuned MLEM"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, columnspacing=1.1)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.87, bottom=0.27, wspace=0.13)
    fig.savefig(os.path.join(out, "fig_posterior_mean.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- qualitative figure ------------------------------
def representative_slice(R, split, dose, metric):
    """The slice with the median per-slice score of the LiSch mean of 16."""
    scores = R.test(split, "lisch", dose, 16).per_slice(metric)
    ranked = sorted((v, s) for s, v in scores.items() if np.isfinite(v))
    return ranked[len(ranked) // 2][1]


def fig_qualitative(R, data_dir, plt, sl, out, split="dev", doses=(2.5, 50.0)):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    lookup = {(a, d): R.test(split, ARMS[a][0], d, ARMS[a][1]) for a in ARMS for d in doses}
    mask = brain_masks(split, data_dir)[sl]
    display_mask = axial(mask)
    rows, cols = np.nonzero(display_mask)
    padding, score_padding = 4, 10
    crop = (slice(max(rows.min() - padding, 0), rows.max() + score_padding + 1),
            slice(max(cols.min() - padding, 0), cols.max() + padding + 1))
    display_mask = display_mask[crop]
    groups = [("Classical", [("mlem", "MLEM"), ("map_rdp", "MAP-RDP")], "#414B58"),
              ("LiSch", [("lisch1", "1 sample"), ("lisch16", "Mean of 16")], COL["lisch16"]),
              ("PET-DDS", [("pet_dds1", "1 sample"), ("pet_dds16", "Mean of 16")], COL["pet_dds16"])]
    activity, panel_scores = {}, {}
    for d in doses:
        rec = lookup[("lisch16", d)].recon()
        j = list(rec["indices"]).index(sl)
        ref = np.asarray(rec["ref"][j], dtype=np.float64)
        scale = float(np.percentile(ref[mask], 99.5))
        activity[("reference", d)] = ref / scale
        for _, methods, _ in groups:
            for method, _ in methods:
                if lookup.get((method, d)) is None:
                    continue
                if method != "lisch16":
                    data = lookup[(method, d)].recon()
                    index = list(data["indices"]).index(sl)
                else:
                    data, index = rec, j
                image = np.asarray(data["images"][index, 0], dtype=np.float64)
                activity[(method, d)] = image / scale
                panel_scores[(method, d)] = psnr_of(image, ref, mask)

    width, dose_gap, gap, group_gap = 6.0, 0.32, 0.028, 0.076
    n_panels = sum(len(methods) for _, methods, _ in groups)
    cell_w = (width - dose_gap - gap * (n_panels - len(groups)) - group_gap * (len(groups) - 1)) / (n_panels + 1)
    cell_h = cell_w * display_mask.shape[0] / display_mask.shape[1]
    row_gap, bottom, top = 0.048, 0.38, 0.41
    grid_h = len(doses) * cell_h + (len(doses) - 1) * row_gap
    height = bottom + grid_h + top
    fig = plt.figure(figsize=(width, height))
    activity_map = plt.get_cmap("inferno").with_extremes(bad="#18202A")

    def panel(x, y, method, dose):
        ax = fig.add_axes([x / width, y / height, cell_w / width, cell_h / height])
        ax.set_axis_off()
        image = activity.get((method, dose))
        if image is None:
            return ax
        shown = np.ma.masked_where(~display_mask, axial(image)[crop])
        ax.imshow(shown, cmap=activity_map, vmin=0, vmax=1, interpolation="nearest")
        score = panel_scores.get((method, dose))
        if score is not None and np.isfinite(score):
            ax.text(0.50, 0.035, f"{score:.1f} dB", ha="center", va="bottom", transform=ax.transAxes, fontsize=7,
                    color="white", bbox={"facecolor": "#111820", "edgecolor": "none", "alpha": 0.90, "pad": 1.2})
        return ax

    ref = panel(0, bottom + (grid_h - cell_h) / 2, "reference", doses[0])
    ref.set_title("Reference", fontsize=8, pad=4)
    for xpos, letter, alignment in ((0.055, "R", "left"), (0.945, "L", "right")):
        ref.text(xpos, 0.955, letter, transform=ref.transAxes, ha=alignment, va="top", color="white", fontsize=7)
    grid_top = bottom + grid_h
    for i, d in enumerate(doses):
        y = grid_top - (i + 1) * cell_h - i * row_gap
        fig.text((cell_w + dose_gap / 2) / width, (y + cell_h / 2) / height, f"{d:g}%",
                 rotation=90, ha="center", va="center", fontsize=8, fontweight="bold")
    x = cell_w + dose_gap
    for name, methods, color in groups:
        start = x
        for method, tick in methods:
            for i, d in enumerate(doses):
                y = grid_top - (i + 1) * cell_h - i * row_gap
                ax = panel(x, y, method, d)
                if i == 0:
                    ax.set_title(tick, fontsize=7.5, pad=3)
            x += cell_w + gap
        end = x - gap
        line_y = (grid_top + 0.20) / height
        fig.add_artist(plt.Line2D([start / width, end / width], [line_y, line_y], color=color, linewidth=1.1))
        fig.text((start + end) / (2 * width), (grid_top + 0.238) / height, name, color=color,
                 ha="center", va="bottom", fontweight="bold")
        x = end + group_gap
    cax = fig.add_axes([0.415, 0.215 / height, 0.17, 0.065 / height])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1.0), cmap=activity_map), cax=cax, orientation="horizontal",
                       ticks=[0, 1.0])
    bar.set_ticklabels(["0", f"{1.0:.2g}"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=1.5, labelsize=6.5, pad=0.8)
    fig.text(0.415 + 0.085, 0.020 / height, "Activity / reference P99.5", ha="center", va="bottom", fontsize=7)
    fig.savefig(os.path.join(out, "fig_qualitative.pdf"), dpi=500)
    plt.close(fig)


# ---------------------------------------------------------------- lesion figure ------------------------------------
def sweep_points(R):
    """Validation lesion sweep: brain PSNR and the median matched-noise Delta CRC of every setting."""
    pts = []
    curves = {d: slice_curves(R.curve("val_lesion", d)) for d in DOSES if R.curve("val_lesion", d)}
    for r in R.experiment("lesion_sweep", split="val_lesion", samples=8):
        if r.dose not in curves:
            continue
        crc, bgv = r.per_slice("crc"), r.per_slice("bg_variability")
        dc, sd = [], []
        for i, (xs, ys, ss) in sorted(curves[r.dose].items()):
            if i not in crc or crc[i] != crc[i] or not xs[0] <= bgv[i] <= xs[-1]:
                continue
            dc.append(crc[i] - float(np.interp(bgv[i], xs, ys)))
            sd.append(float(np.interp(bgv[i], xs, ss)))
        pts.append({"arm": "lisch16" if r.method == "lisch" else "pet_dds16", "dose": r.dose,
                    "T": r.settings["num_steps"],
                    "knob": r.settings["mlem_iterations"] if r.method == "lisch" else r.settings["beta"],
                    "psnr": r.mean("psnr_brain"), "dcrc": float(np.median(dc)) if dc else float("nan"),
                    "std_r": float(np.nanmean(sd)) if sd else float("nan")})
    return pts


def fig_lesion(R, points, plt, out):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(6.0, 4.08))
    test = fig.add_gridspec(1, 3, left=0.128, right=0.987, top=0.874, bottom=0.61, wspace=0.15)
    val = fig.add_gridspec(1, 4, left=0.128, right=0.987, top=0.405, bottom=0.18, wspace=0.19)
    curves = {}
    for d in LESION_DOSES:
        rows = R.curve("dev_lesion", d)
        if rows:
            curves[d] = [(m["bg_variability"], m["crc"]) for _, m in curve_means(rows) if "crc" in m]
    ax0 = None
    methods = ("mlem", "map_rdp", "unet", "lisch1", "lisch16", "pet_dds1", "pet_dds16", "pet_dds16_t50")
    curve_color = "#717B87"
    for col, d in enumerate(LESION_DOSES):
        ax = fig.add_subplot(test[col], sharey=ax0)
        if ax0 is None:
            ax0 = ax
        if d in curves:
            ax.plot(*zip(*curves[d]), color=curve_color, lw=1.25, zorder=1)
        for method in methods:
            long_chain = method == "pet_dds16_t50"
            r = long_chain_run(R, "dev_lesion", d) if long_chain else R.test("dev_lesion", ARMS[method][0], d,
                                                                              ARMS[method][1])
            if r is None:
                continue
            color = COL["pet_dds16" if long_chain else method]
            marker = "*" if long_chain else MARK[method]
            single = method in SINGLE
            ax.plot(r.mean("bg_variability"), r.mean("crc"), marker=marker, ls="none", color=color,
                    ms=7 if long_chain else 5.4, mfc="white" if single else color,
                    mec=color if single else "white", mew=0.65, zorder=3)
        ax.set_title(f"{d:g}% dose", pad=3)
        ax.tick_params(labelleft=col == 0)
        ax.locator_params(axis="both", nbins=4)
    ax0.set_ylabel("CRC")
    fig.text(0.555, 0.524, "Background variability", ha="center")
    fig.text(0.128, 0.946, "(a) Development test  ·  Hot-lesion contrast and noise", fontweight="bold")
    ax0 = None
    for col, d in enumerate(DOSES):
        ax = fig.add_subplot(val[col], sharey=ax0)
        if ax0 is None:
            ax0 = ax
        selected = [q for q in points if q["dose"] == d and np.isfinite(q["dcrc"])]
        ax.set_title(f"{d:g}% dose", pad=3)
        ax.tick_params(labelleft=col == 0)
        ax.locator_params(axis="both", nbins=4)
        if not selected:
            continue
        margin = float(np.nanmean([q["std_r"] for q in selected]))
        ax.axhspan(-margin, margin, color="#E2E8F0", lw=0, zorder=0)
        ax.axhline(0, color=curve_color, lw=0.7)
        for method in ("lisch16", "pet_dds16"):
            arm = [q for q in selected if q["arm"] == method]
            if not arm:
                continue
            top = max(q["psnr"] for q in arm)
            for nearby in (False, True):
                group = [q for q in arm if (q["psnr"] >= top - 0.5) == nearby]
                ax.plot([q["psnr"] for q in group], [q["dcrc"] for q in group], marker=MARK[method],
                        ls="none", color=COL[method], ms=4.4 if nearby else 3.4,
                        mfc=COL[method] if nearby else "white", mew=0.7, alpha=1.0 if nearby else 0.72)
        cfg = method_settings("pet_dds", d, 16)
        chosen = next((q for q in selected if q["arm"] == "pet_dds16" and q["T"] == cfg["num_steps"]
                       and abs(q["knob"] - cfg["beta"]) < 1e-9), None)
        if chosen:
            ax.plot(chosen["psnr"], chosen["dcrc"], "o", ms=8.1, mfc="none", mec="#202832", mew=0.85)
    ax0.set_ylabel(r"Matched-noise $\Delta$CRC")
    fig.text(0.555, 0.091, "Brain-mask PSNR (dB)", ha="center")
    fig.text(0.128, 0.467, "(b) Validation  ·  Hot-lesion operating points", fontweight="bold")
    legend = [Line2D([], [], color=curve_color, label="MLEM trajectory")]
    for method in ("map_rdp", "unet", "lisch16", "pet_dds16", "pet_dds16_t50"):
        longer_run = method == "pet_dds16_t50"
        name = r"PET-DDS, $T=50$" if longer_run else NAME[method]
        legend.append(Line2D([], [], color=COL["pet_dds16" if longer_run else method],
                             marker="*" if longer_run else MARK[method], ls="none", ms=5.0, label=name))
    fig.legend(handles=legend, loc="lower center", ncol=6, frameon=False, handlelength=1.3, columnspacing=0.9)
    fig.savefig(os.path.join(out, "fig_lesion.pdf"))
    plt.close(fig)


def long_chain_run(R, split, dose):
    rs = R.experiment("long_chain", split=split, method="pet_dds", samples=16, dose=dose)
    return rs[-1] if rs else None


# ---------------------------------------------------------------- uncertainty --------------------------------------
def calibration_runs(R):
    """{(arm, dose): validation run with the 14-subject prior}; arm lisch16, pet_dds16, pet_dds16_t50."""
    out = {}
    for d in DOSES:
        for arm, method in (("lisch16", "lisch"), ("pet_dds16", "pet_dds")):
            rs = R.experiment("calibration_14subj", method=method, dose=d, samples=16,
                              settings=method_settings(method, d, 16))
            if rs:
                out[(arm, d)] = rs[-1]
        rs = R.experiment("calibration_14subj", method="pet_dds", dose=d, samples=16,
                          settings={**method_settings("pet_dds", d, 16), "num_steps": 50})
        if rs and method_settings("pet_dds", d, 16)["num_steps"] != 50:
            out[("pet_dds16_t50", d)] = rs[-1]
    return out


def unseen_uncertainty(R, data_dir, num):
    """Calibrated intervals applied to the unseen subjects: brain miscoverage per subject (healthy sets), lesion
    miscoverage and std_lesion / std_background (lesion sets)."""
    cal = calibration_runs(R)
    out = {}
    for arm in ("lisch16", "pet_dds16", "pet_dds16_t50"):
        means = []
        for d in DOSES:
            if (arm, d) not in cal:
                continue
            kappa = unc.calibrate(cal[(arm, d)].path, "val", data_dir)
            res = {"kappa": kappa}
            healthy = [R.test(s, ARMS[arm][0], d, 16) for s in UNSEEN] if arm != "pet_dds16_t50" else []
            if healthy and all(healthy):
                mc = [unc.evaluate(r.path, r.split, data_dir, [kappa])["miscov"][0] for r in healthy]
                res["brain"] = mc
                means.append(round(float(np.mean(mc)), 3))
                num.add(f"unseen_{arm}_brain_miscoverage_max_{d:g}", f"{max(round(m, 3) for m in mc):.3f}",
                        f"{arm}: largest per-subject brain miscoverage of the calibrated 90 % interval, {d:g} %")
                num.add(f"unseen_{arm}_brain_miscoverage_mean_{d:g}", f"{np.mean(mc):.3f}",
                        f"{arm}: brain miscoverage, mean over the unseen subjects, {d:g} %")
            lesion = [R.test(f"{s}_lesion", ARMS[arm][0], d, 16) if arm != "pet_dds16_t50"
                      else long_chain_run(R, f"{s}_lesion", d) for s in UNSEEN]
            if all(lesion):
                ev = [unc.evaluate(r.path, r.split, data_dir, [kappa]) for r in lesion]
                res["lesion"] = float(np.mean([e["miscov_lesion"] for e in ev]))
                res["ratio"] = float(np.mean([e["std_ratio"] for e in ev]))
                num.add(f"unseen_{arm}_lesion_miscoverage_{d:g}", f"{res['lesion']:.3f}",
                        f"{arm}: lesion-voxel miscoverage on the unseen lesion sets, {d:g} %")
                num.add(f"unseen_{arm}_std_ratio_{d:g}", f"{res['ratio']:.2f}",
                        f"{arm}: std in lesions / std in the background, unseen lesion sets, {d:g} %")
            out[(arm, d)] = res
        if means:
            num.add(f"unseen_{arm}_brain_miscoverage_mean_range", f"{min(means):.3f}--{max(means):.3f}",
                    f"{arm}: brain miscoverage (mean over subjects), range over doses")
    return cal, out


def dev_uncertainty(R, data_dir, num):
    """Calibration on validation with the 18-subject prior (the K = 16 runs of k_curves), applied to the development
    subject: brain miscoverage at kappa and at the Gaussian 1.645, lesion miscoverage at kappa."""
    for arm, method in (("lisch16", "lisch"), ("pet_dds16", "pet_dds")):
        for d in DOSES:
            src = R.experiment("k_curves", method=method, dose=d, samples=16, settings=method_settings(method, d, 16))
            test = R.test("dev", method, d, 16)
            if not src or test is None:
                continue
            kappa = unc.calibrate(src[-1].path, "val", data_dir)
            ev = unc.evaluate(test.path, "dev", data_dir, [kappa, 1.645])
            num.add(f"dev_{arm}_kappa_{d:g}", f"{kappa:.2f}", f"{arm}: interval multiplier from validation, {d:g} %")
            num.add(f"dev_{arm}_brain_miscoverage_calibrated_{d:g}", f"{ev['miscov'][0]:.3f}",
                    f"{arm}: development-subject brain miscoverage at the calibrated multiplier, {d:g} %")
            num.add(f"dev_{arm}_brain_miscoverage_gaussian_{d:g}", f"{ev['miscov'][1]:.3f}",
                    f"{arm}: development-subject brain miscoverage at the Gaussian 1.645, {d:g} %")
            les = R.test("dev_lesion", method, d, 16)
            if les is not None:
                e = unc.evaluate(les.path, "dev_lesion", data_dir, [kappa])
                num.add(f"dev_{arm}_lesion_miscoverage_{d:g}", f"{e['miscov_lesion']:.3f}",
                        f"{arm}: development lesion-set lesion miscoverage at the calibrated multiplier, {d:g} %")


def coverage(R, data_dir, cal, num, dose=2.5):
    """Calibrated intervals on the unseen subjects' lesion slices: miss rate against the multiplier for brain and
    lesion voxels, the one-sided (above) lesion miss rate, the multiplier at which lesion miscoverage first reaches 0.10,
    and the profile slice (median PET-DDS lesion miscoverage)."""
    grid0 = np.round(np.arange(0.0, 10.0001, 0.02), 4)
    out, share, ranked = {"dose": dose, "arms": {}}, [], []
    for arm in ("lisch16", "pet_dds16"):
        kappa = unc.calibrate(cal[(arm, dose)].path, "val", data_dir)
        grid = np.unique(np.r_[grid0, kappa])
        at = int(np.flatnonzero(grid == kappa)[0])
        sub = {"brain": [], "lesion": [], "fine": [], "above": []}
        for s in UNSEEN:
            r = R.test(f"{s}_lesion", ARMS[arm][0], dose, 16)
            mean, std, ref, idx = unc.load(r.path)
            brain = brain_masks(r.split, data_dir)[idx]
            les = lesion_rois_in_brain(r.split, data_dir)[0][idx].any(1)
            has = [i for i in range(len(idx)) if les[i].any()]
            rl = unc.per_slice_risk(mean[has], std[has], ref[has], les[has], grid)
            sub["lesion"].append(rl.mean(0))
            sub["brain"].append(unc.per_slice_risk(mean[has], std[has], ref[has], brain[has], grid).mean(0))
            sub["fine"].append(unc.per_slice_risk(mean[has], std[has], ref[has], les[has], unc.KAPPAS).mean(0))
            sub["above"].append(np.mean([np.mean([unc.interval_miscoverage(mean[i, k], std[i, k], ref[i], les[i], [kappa],
                                                                           side="above")[0]
                                                  for k in range(mean.shape[1])]) for i in has]))
            if arm == "pet_dds16":
                ranked += [(float(rl[n, at]), s, has[n]) for n in range(len(has))]
            if arm == "lisch16":
                share += [les[i].sum() / brain[i].sum() for i in has]
        cur = {k: np.mean(v, 0) for k, v in sub.items()}
        fine_ok = np.flatnonzero(cur["fine"] <= unc.ALPHA)
        kneed = float(unc.KAPPAS[fine_ok[0]]) if len(fine_ok) else float("nan")
        out["arms"][arm] = {"kappa": kappa, "grid": grid, "brain": cur["brain"], "lesion": cur["lesion"], "kneed": kneed}
        lab = f"{arm}, {dose:g} %, unseen lesion slices"
        num.add(f"coverage_{arm}_kappa", f"{kappa:.2f}", f"{lab}: interval multiplier (validation, 14-subject prior)")
        num.add(f"coverage_{arm}_lesion_miscoverage", f"{float(cur['lesion'][at]):.3f}", f"{lab}: lesion miscoverage")
        num.add(f"coverage_{arm}_brain_miscoverage", f"{float(cur['brain'][at]):.3f}", f"{lab}: brain miscoverage")
        num.add(f"coverage_{arm}_lesion_miscoverage_above", f"{float(cur['above']):.3f}",
                f"{lab}: lesion voxels above the interval")
        num.add(f"coverage_{arm}_kappa_needed", f"{kneed:.1f}", f"{lab}: smallest multiplier with lesion miscoverage <= 0.10")
        num.add(f"coverage_{arm}_kappa_needed_ratio", f"{kneed / kappa:.1f}", f"{lab}: needed / calibrated multiplier")
    num.add("coverage_lesion_share_of_brain_percent", f"{100 * float(np.median(share)):.1f}",
            f"lesion voxels as a share of brain voxels, median over the unseen lesion slices, {dose:g} %")
    num.add("coverage_lesion_slices", str(len(share)), "unseen lesion slices with a scored lesion")
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    _, s, i = ranked[len(ranked) // 2]
    r = R.test(f"{s}_lesion", "pet_dds", dose, 16)
    mean, std, ref, idx = unc.load(r.path)
    les3 = lesion_rois_in_brain(r.split, data_dir)[0][idx][i]
    biggest = les3[int(np.argmax(les3.reshape(len(les3), -1).sum(1)))]
    out["profile"] = {"subject": s, "index": int(idx[i]), "kappa": out["arms"]["pet_dds16"]["kappa"],
                      "ref": axial(ref[i]), "mean": axial(mean[i, 0]), "std": axial(std[i, 0]),
                      "brain": axial(brain_masks(r.split, data_dir)[idx][i]), "lesions": axial(les3.any(0)),
                      "lesion": axial(biggest)}
    num.add("coverage_profile_subject", s.replace("subject", ""), "subject of the profile in the coverage figure")
    num.add("coverage_profile_slice", str(int(idx[i])), "slice of the profile in the coverage figure")
    return out


def fig_coverage(cov, plt, out):
    from matplotlib.lines import Line2D
    p = cov["profile"]
    fig = plt.figure(figsize=(6.0, 1.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.78, 1.45, 1.75], left=0.005, right=0.995, top=0.86, bottom=0.2,
                          wspace=0.32)
    ys, xs = np.nonzero(p["lesion"])
    row = int(np.round(ys.mean()))
    x0, x1 = max(int(xs.min()) - 14, 0), min(int(xs.max()) + 15, p["ref"].shape[1])
    ax = fig.add_subplot(gs[0])
    scale = float(np.percentile(p["ref"][p["brain"]], 99.5))
    by, bx = np.nonzero(p["brain"])
    r0, r1, c0, c1 = max(by.min() - 3, 0), by.max() + 4, max(bx.min() - 3, 0), bx.max() + 4
    ax.imshow(np.where(p["brain"], p["ref"], np.nan)[r0:r1, c0:c1], interpolation="nearest", vmin=0, vmax=scale,
              cmap=plt.get_cmap("inferno").with_extremes(bad="#18202A"))
    ax.contour(p["lesions"][r0:r1, c0:c1], levels=[0.5], colors="#38D9F5", linewidths=0.7)
    ax.plot([x0 - c0, x1 - 1 - c0], [row - r0, row - r0], color="white", lw=1.0)
    ax.set_axis_off()
    ax.set_title("Reference", pad=2)
    ax = fig.add_subplot(gs[1])
    x = np.arange(x0, x1)
    ref, mean, half = p["ref"][row, x0:x1], p["mean"][row, x0:x1], p["kappa"] * p["std"][row, x0:x1]
    lx = np.flatnonzero(p["lesion"][row, x0:x1])
    ax.axvspan(x[lx.min()] - 0.5, x[lx.max()] + 0.5, color="#38D9F5", alpha=0.14, lw=0)
    ax.fill_between(x, mean - half, mean + half, color=COL["pet_dds16"], alpha=0.22, lw=0)
    ax.plot(x, mean, color=COL["pet_dds16"], lw=1.3)
    ax.plot(x, ref, color="#202832", lw=1.1)
    miss = (np.abs(ref - mean) > half) & p["brain"][row, x0:x1]
    ax.plot(x[miss], ref[miss], "x", color="#C0392B", ms=3.6, mew=0.9)
    ax.set_xticks([])
    ax.set_xlabel("Position along the line", labelpad=2)
    ax.set_ylabel("Activity (a.u.)", labelpad=2)
    top = float(max(ref.max(), (mean + half).max()))
    ax.set_ylim(top=1.32 * top)
    ax.locator_params(axis="y", nbins=4)
    ax.legend(handles=[Line2D([], [], color="#202832", lw=1.1, label="Reference"),
                       Line2D([], [], color=COL["pet_dds16"], lw=1.3, label=r"Mean $\pm\hat\kappa\sigma$"),
                       Line2D([], [], color="#C0392B", marker="x", ls="none", ms=3.6, label="Outside")],
              loc="upper center", ncol=3, frameon=False, handlelength=1.2, columnspacing=0.7, handletextpad=0.4,
              borderaxespad=0.1, fontsize=6.8)
    ax.set_title("PET-DDS mean of 16", pad=2)
    ax = fig.add_subplot(gs[2])
    ax.axhline(0.1, color="#717B87", lw=0.8, ls=":")
    for arm in ("lisch16", "pet_dds16"):
        a = cov["arms"][arm]
        at = int(np.flatnonzero(a["grid"] == a["kappa"])[0])
        ax.plot(a["grid"], a["brain"], color=COL[arm], lw=1.3)
        ax.plot(a["grid"], a["lesion"], color=COL[arm], lw=1.3, ls="--")
        ax.plot([a["kappa"]] * 2, [a["brain"][at], a["lesion"][at]], color=COL[arm], lw=0.8, ls=":")
        ax.plot(a["kappa"], a["lesion"][at], "o", color=COL[arm], ms=3.8, mec="white", mew=0.5)
        ax.plot(a["kappa"], a["brain"][at], "s", color=COL[arm], ms=3.4, mec="white", mew=0.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"Interval multiplier $\kappa$", labelpad=2)
    ax.set_ylabel("Miscoverage", labelpad=2)
    ax.legend(handles=[Line2D([], [], color=COL["lisch16"], lw=1.3, label="LiSch"),
                       Line2D([], [], color=COL["pet_dds16"], lw=1.3, label="PET-DDS"),
                       Line2D([], [], color="#414B58", lw=1.3, label="Brain"),
                       Line2D([], [], color="#414B58", lw=1.3, ls="--", label="Lesion")],
              loc="upper right", ncol=2, frameon=False, handlelength=1.6, columnspacing=0.8, borderaxespad=0.1,
              labelspacing=0.25, fontsize=6.8)
    ax.set_title(r"Miss rate vs. width ($\hat\kappa$: markers)", pad=2)
    fig.text(0.005, 0.95, "(a)", fontweight="bold")
    fig.text(0.585, 0.95, "(b)", fontweight="bold")
    fig.savefig(os.path.join(out, "fig_coverage.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- other quoted numbers --------------------------------
def development_numbers(R, num):
    """Development subject: U-Net - MLEM brain PSNR; lesion-set CRC, BGV, runtimes and matched-noise Delta CRC."""
    meds = []
    for d in DOSES:
        a, b = R.test("dev", "unet", d), R.test("dev", "mlem", d)
        if a and b:
            va, vb = a.per_slice("psnr_brain"), b.per_slice("psnr_brain")
            ids = sorted(set(va) & set(vb))
            meds.append(round(paired_compare([va[i] for i in ids], [vb[i] for i in ids])["median_diff"], 2))
    if meds:
        num.add("dev_unet_minus_mlem_psnr_range", f"{signed(min(meds))} to {signed(max(meds))}",
                "development subject: U-Net - MLEM brain PSNR (dB), median over slices, range over doses")
    for arm in ARMS:
        runtimes = []
        for d in LESION_DOSES:
            r = R.test("dev_lesion", ARMS[arm][0], d, ARMS[arm][1])
            if r is None:
                continue
            for key, name, nd in (("crc", "crc", 3), ("bg_variability", "bgv", 3), ("runtime_s", "runtime_s", 1)):
                num.add(f"dev_lesion_{arm}_{name}_{d:g}", fmt(r.mean(key), nd), f"development lesion set, {arm}, {d:g} %: "
                        f"{name} (mean over slices)")
            runtimes.append(r.mean("runtime_s"))
            cur = R.curve("dev_lesion", d)
            if cur and arm != "mlem":
                crc, bgv = r.per_slice("crc"), r.per_slice("bg_variability")
                a_, b_ = [], []
                for i, (xs, ys, ss) in sorted(slice_curves(cur).items()):
                    if i not in crc or crc[i] != crc[i] or not xs[0] <= bgv[i] <= xs[-1]:
                        continue
                    a_.append(crc[i])
                    b_.append(float(np.interp(bgv[i], xs, ys)))
                if len(a_) >= 5:
                    q = paired_compare(a_, b_)
                    num.add(f"dev_lesion_{arm}_matched_dcrc_{d:g}", signed(q["median_diff"], 3),
                            f"development lesion set, {arm}, {d:g} %: CRC - MLEM CRC at matched noise, median over slices")
        if runtimes:
            nd = 3 if arm == "unet" else 2 if arm == "map_rdp" else 1
            num.add(f"dev_lesion_{arm}_runtime_range", f"{min(runtimes):.{nd}f}--{max(runtimes):.{nd}f}",
                    f"development lesion set, {arm}: runtime per reconstruction (s), range over 2.5-10 %")
    for d in LESION_DOSES:
        r = long_chain_run(R, "dev_lesion", d)
        if r:
            num.add(f"dev_lesion_pet_dds16_t50_runtime_s_{d:g}", fmt(r.mean("runtime_s"), 1),
                    f"development lesion set, PET-DDS mean of 16 with T = 50, {d:g} %: runtime (s)")


def long_chain_numbers(R, num):
    """Unseen subjects: matched-noise Delta CRC of PET-DDS mean of 16 with T = 50."""
    for d in LESION_DOSES:
        runs = [long_chain_run(R, f"{s}_lesion", d) for s in UNSEEN]
        curves = [R.curve(f"{s}_lesion", d) for s in UNSEEN]
        if not all(runs) or not all(curves):
            continue
        g = [np.array([v[0] for v in matched(r, slice_curves(c)).values()]) for r, c in zip(runs, curves)]
        q = hierarchical_compare(g)
        num.add(f"unseen_pet_dds16_t50_matched_dcrc_{d:g}", signed(q["estimate"], 3),
                f"unseen lesion sets, PET-DDS mean of 16 with T = 50 - MLEM at matched noise, {d:g} %")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R, num = Results(a.results), Numbers()
    table_unseen(R, num, a.out)
    table_lesions(R, num, a.out)
    table_dose_transfer(R, num, a.out)
    table_unvalidated_doses(R, num, a.out)
    curves = {f: k_curves(R, f) for f in (1, 16)}
    for k in (1, 16):
        if ("PET-DDS", 2.5, k) in curves[1]:
            num.add(f"val_pet_dds_k{k}_settings1_psnr_2.5", fmt(curves[1][("PET-DDS", 2.5, k)]),
                    f"validation brain PSNR (dB), PET-DDS at its one-sample settings with K = {k}, 2.5 %")
    for arm, method, k in (("lisch1", "lisch", 1), ("lisch16", "lisch", 16)):
        num.add(f"{arm}_num_steps_2.5", str(method_settings(method, 2.5, k)["num_steps"]), f"{arm}: steps T at 2.5 %")
    sl = representative_slice(R, "dev", 2.5, "psnr_brain")
    num.add("qualitative_slice", str(sl), "development slice of the qualitative figure (median LiSch K=16 PSNR, 2.5 %)")
    development_numbers(R, num)
    long_chain_numbers(R, num)
    cal, _ = unseen_uncertainty(R, a.data, num)
    dev_uncertainty(R, a.data, num)
    cov = coverage(R, a.data, cal, num)
    plt = mpl()
    fig_posterior_mean(R, curves, plt, a.out)
    fig_qualitative(R, a.data, plt, sl, a.out)
    fig_lesion(R, sweep_points(R), plt, a.out)
    fig_coverage(cov, plt, a.out)
    num.write(os.path.join(a.out, "numbers.csv"))
    print(f"{len(num.rows)} numbers, 4 tables, 4 figures -> {a.out}")


if __name__ == "__main__":
    main()
