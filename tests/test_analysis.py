import importlib.util
import os

import numpy as np
import yaml

from petrecon import discrepancy as disc
from petrecon.lesions import curve_means, matched_delta_crc, slice_curves
from petrecon.stats import hierarchical_compare, hierarchical_noninferiority, holm, paired_compare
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
    assert counts == {"k_curves": 47, "calibration_14subj": 11, "long_chain": 15, "lesion_sweep": 160,
                      "dose_transfer_val": 30, "dose_transfer_test": 14}


def test_test_run_count():
    spec = importlib.util.spec_from_file_location("rt", os.path.join(REPO, "scripts", "run_tests.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert len(m.RUNS) == 320 + 24  # 10 splits x 8 methods x 4 doses; 4 cold-lesion sets x 2 means x 3 doses


def test_noninferiority():
    g = [np.full(20, -0.01), np.full(20, 0.02), np.full(20, -0.02), np.full(20, 0.0)]
    q = hierarchical_noninferiority(g, 0.05)
    assert np.isclose(q["estimate"], -0.0025) and q["noninferior"] and q["p_ni"] < 0.05
    assert not hierarchical_noninferiority([x - 0.06 for x in g], 0.05)["noninferior"]


def test_deviance():
    rng = np.random.default_rng(0)
    q = np.full(200_000, 50.0)
    y = rng.poisson(q).astype(float)
    assert disc.deviance(q, q) == 0.0
    assert abs(disc.deviance(y, q) / disc.expected_deviance(q) - 1) < 0.01  # the truth fits to the noise level
    lam, e = disc.expected_deviance_table()
    assert np.isclose(e[np.searchsorted(lam, 1000.0)], 1.0, atol=1e-3)  # e(lam) -> 1 at high counts
    q = np.full(200_000, 0.5)
    y = rng.poisson(q).astype(float)
    assert abs(disc.deviance(y, q) / disc.expected_deviance(q) - 1) < 0.01  # also at low counts, where e(lam) != 1


def test_transfer_rules():
    assert disc.select_level({10: 1.00358, 15: 0.99955, 21: 0.99771, 40: 0.99509}) == 15
    assert disc.select_level({21: 1.00202, 30: 0.99871, 40: 0.99696}) == 21  # 30 is closest; 21 ties within 0.001
    assert disc.select_level({30: 1.00513, 40: 1.00103, 60: 0.99790}) == 40
    levels = {2.5: 15, 5.0: 21, 10.0: 40, 50.0: 80}
    assert [disc.loglog_interpolate(levels, d) for d in (7.5, 25.0)] == [31, 59]
    mlem = {2.5: 15, 5.0: 25, 10.0: 40, 50.0: 80}
    assert [disc.loglog_interpolate(mlem, d) for d in (7.5, 25.0)] == [33, 59]
    assert disc.plugin_level([28, 30, -1]) == 31  # median of 29, 31, 301
