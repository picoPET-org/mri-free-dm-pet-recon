"""Find and read the outputs of the run scripts under one results folder:

    <results>/tests/<split>/<method>[_k<samples>]_dose<dose>/        scripts/run_tests.py (or reconstruct.py)
    <results>/experiments/<experiment>/<split>/<run>/                 scripts/run_experiment.py
    <results>/curves/mlem_curve_<split>_dose<dose>.csv                scripts/mlem_curve.py
    <results>/tuning/<method>[_k<samples>]_dose<dose>.csv             scripts/tune.py

A run folder holds run.json (method, samples, split, dose, prior, settings), scores.csv (per slice), scores.json
(summary) and reconstruction.pt.
"""
import csv
import glob
import json
import os

import yaml

from .data import dose_str

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Run:
    def __init__(self, path):
        self.path = path
        self.info = json.load(open(os.path.join(path, "run.json")))
        self.method, self.samples = self.info["method"], int(self.info["samples"])
        self.split, self.dose = self.info["split"], float(self.info["dose"])
        self.settings = self.info["settings"]
        self._rows = self._summary = None

    @property
    def rows(self):
        if self._rows is None:
            self._rows = list(csv.DictReader(open(os.path.join(self.path, "scores.csv"))))
        return self._rows

    def per_slice(self, key):
        """{slice: value} (nan where the slice has no value)."""
        return {int(q["slice"]): float(q.get(key) or "nan") for q in self.rows}

    @property
    def summary(self):
        if self._summary is None:
            self._summary = json.load(open(os.path.join(self.path, "scores.json")))["summary"]
        return self._summary

    def mean(self, key, stat="mean"):
        v = self.summary.get(key)
        return None if not v else v[stat]

    def recon(self):
        import torch
        return torch.load(os.path.join(self.path, "reconstruction.pt"), map_location="cpu", weights_only=False)

    def __repr__(self):
        return f"Run({self.path})"


def method_settings(method, dose, samples):
    """Selected settings of a method (configs/methods); for lisch / pet_dds those of 1 or 16 samples."""
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "methods", f"{method}.yaml")))
    return dict((cfg["samples"][samples] if "samples" in cfg else cfg["doses"])[dose_str(dose)])


def same_settings(run, settings):
    """True if the run used these settings (the prior entry is ignored)."""
    s = {k: v for k, v in run.settings.items() if k != "prior"}
    return set(s) == set(settings) and all(str(s[k]) == str(settings[k]) if isinstance(settings[k], str)
                                           else abs(float(s[k]) - float(settings[k])) <= 1e-12 * max(1, abs(float(settings[k])))
                                           for k in settings)


class Results:
    def __init__(self, root):
        self.root = root
        self.tests = [Run(os.path.dirname(f)) for f in sorted(glob.glob(os.path.join(root, "tests", "*", "*", "run.json")))]
        self.experiments = {}
        for f in sorted(glob.glob(os.path.join(root, "experiments", "*", "*", "*", "run.json"))):
            r = Run(os.path.dirname(f))
            self.experiments.setdefault(r.info.get("experiment") or f.split(os.sep)[-4], []).append(r)

    def test(self, split, method, dose, samples=1):
        """The test run of a method (selected settings, the split's prior) or None."""
        for r in self.tests:
            if r.split == split and r.method == method and r.samples == samples and r.dose == float(dose):
                return r
        return None

    def experiment(self, name, **where):
        """Runs of an experiment matching the keyword filters (split, method, samples, dose, settings: subset of
        settings that must be equal)."""
        out = []
        for r in self.experiments.get(name, []):
            if "split" in where and r.split != where["split"]:
                continue
            if "method" in where and r.method != where["method"]:
                continue
            if "samples" in where and r.samples != where["samples"]:
                continue
            if "dose" in where and r.dose != float(where["dose"]):
                continue
            if "settings" in where and not same_settings(r, where["settings"]):
                continue
            out.append(r)
        return out

    def curve(self, split, dose):
        from .lesions import read_curve
        path = os.path.join(self.root, "curves", f"mlem_curve_{split}_dose{dose_str(dose)}.csv")
        return read_curve(path) if os.path.exists(path) else None

    def tuned_validation_psnr(self, method, dose):
        """Validation brain PSNR at the selected setting (scripts/tune.py results)."""
        path = os.path.join(self.root, "tuning", f"{method}_dose{dose_str(dose)}.csv")
        rows = [float(q["psnr_brain"]) for q in csv.DictReader(open(path)) if q.get("psnr_brain") not in ("", "nan")]
        return max(rows)
