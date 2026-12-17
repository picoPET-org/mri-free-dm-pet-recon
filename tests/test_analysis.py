import importlib.util
import os

import numpy as np
import yaml

from petrecon.lesions import curve_means, matched_delta_crc, slice_curves
from petrecon.stats import hierarchical_compare, holm, paired_compare
from petrecon.uncertainty import conformal_risk_kappa, interval_miscoverage

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_paired_and_holm():
    q = paired_compare(np.arange(10.) + 1, np.arange(10.))
    assert q["median_diff"] == 1 and q["ci95"] == [1.0, 1.0] and q["claim"]
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_hierarchical_claim_needs_same_sign():
    g = [np.full(20, 0.5), np.full(20, 0.4), np.full(20, 0.6), np.full(20, -0.1)]
    q = hierarchical_compare(g)
    assert np.isclose(q["estimate"], 0.35) and not q["same_sign"] and not q["claim"]


def test_matched_delta_crc():
    rows = [{"iterations": it, "slice": 3, "crc": c, "bg_variability": b, "crc_std_r": 0.01}
            for it, c, b in ((1, 0.2, 0.05), (2, 0.4, 0.10), (3, 0.6, 0.20))]
    rows.append({"iterations": 1, "slice": 4, "crc": float("nan"), "bg_variability": 0.1, "crc_std_r": float("nan")})
    cur = slice_curves(rows)
    assert list(cur) == [3]
    out = matched_delta_crc({3: 0.5, 4: float("nan")}, {3: 0.15, 4: 0.1}, cur)
    assert np.isclose(out[3][0], 0.0)  # MLEM CRC at BGV 0.15 is 0.5
    assert matched_delta_crc({3: 0.5}, {3: 0.3}, cur) == {}  # outside the curve
    assert [m["crc"] for _, m in curve_means(rows)] == [0.2, 0.4, 0.6]


def test_interval_and_conformal():
    ref = np.array([[0.0, 1.0, 3.0]])
    mask = np.ones((1, 3), bool)
    miss = interval_miscoverage(np.zeros((1, 3)), np.ones((1, 3)), ref, mask, [0.5, 2.0, 5.0])
    assert np.allclose(miss, [2 / 3, 1 / 3, 0])
    kappas = np.array([1.0, 2.0, 3.0])
    risks = np.array([[0.5, 0.05, 0.0]] * 99)
    assert conformal_risk_kappa(risks, kappas, alpha=0.1) == 2.0


def test_experiment_counts():
    spec = importlib.util.spec_from_file_location("re", os.path.join(REPO, "scripts", "run_experiment.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "experiments.yaml")))
    counts = {k: len(m.expand(k, v)) for k, v in cfg.items()}
    assert counts == {"k_curves": 47, "calibration_14subj": 11, "long_chain": 15, "lesion_sweep": 160}
