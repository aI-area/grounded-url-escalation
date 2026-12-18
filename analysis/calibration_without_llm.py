"""Calibration without a language model: is the Stage III gain only recalibration?

For the detector and for every baseline given with ``--baseline``, Platt
scaling is fitted on the development transfers with the same rows and weights
as the final stacker (development URLs that occur in the corpus or the source
are left out, the class share is restored, every transfer has equal weight):

* band-only: only URLs inside the escalation band of that system are rescaled;
* global: every URL is rescaled.

The rescaled scores are evaluated on the 15 test transfers and on the held-out
test sets (if their scores exist), next to the framework itself.

Baselines are given as ``NAME=TEMPLATE`` (see ``grounded_escalation.predictions``);
the template must provide development scores (``{set}`` = ``<target>_test``)
and test scores. Outputs ``results/calibration_cells.csv`` and
``results/calibration.json``.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import calibration_keep, evaluation_rows, held_out_rows, load_dataset
from grounded_escalation.detector import escalation_mask
from grounded_escalation.evaluation import collect
from grounded_escalation.metrics import METRICS, binary_metrics
from grounded_escalation.predictions import load_scores, parse_systems, score_path
from grounded_escalation.stacking import apply_platt, class_restoring_weights, fit_platt


def platt_arms(name, dev, test, tau, C, clip):
    """``dev`` and ``test``: lists of (y, p, keep) and (source, target, y, p)."""
    out, coef = {}, {}
    for band in (True, False):
        parts = []
        for y, p, keep in dev:
            use = escalation_mask(p, tau) if band else np.ones(len(p), bool)
            rows, w = class_restoring_weights(y, use, keep)
            parts.append((p[rows], y[rows], w))
        model = fit_platt(parts, C, clip)
        arm = f"{name}, {'band-only' if band else 'global'} Platt"
        coef[arm] = {"slope": float(model.coef_[0][0]), "intercept": float(model.intercept_[0])}
        out[arm] = [(s, t, y, apply_platt(p, model, escalation_mask(p, tau) if band else None, clip))
                    for s, t, y, p in test]
    out[name] = test
    return out, coef


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baseline", action="append", default=[], metavar="NAME=TEMPLATE")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tau, C, clip = cfg["gate"]["tau"], cfg["stacking"]["C"], cfg["stacking"]["clip"]
    final = {}
    for source, target in cfg.transfers():
        z = np.load(cfg.prediction_file("grounded", "final", "test", source, target))
        final[(source, target)] = z["probability"]

    dev, test = collect(cfg, "dev", tau), collect(cfg, "test", tau)
    systems, coefs = {}, {}
    arms, c = platt_arms("Proposed, detector only", [(d["y"], d["det"], d["keep"]) for d in dev],
                         [(d["source"], d["target"], d["y"], d["det"]) for d in test], tau, C, clip)
    systems.update(arms)
    coefs.update(c)
    systems["Proposed"] = [(d["source"], d["target"], d["y"], final[(d["source"], d["target"])]) for d in test]

    for name, template in parse_systems(a.baseline).items():
        bdev = []
        for source, target in cfg.pairs:
            rows = evaluation_rows(cfg, "dev", source, target)
            y = load_dataset(cfg, target).phishing.to_numpy()[rows].astype(int)
            bdev.append((y, load_scores(template, "dev", source, target, rows), calibration_keep(cfg, source, target, rows)))
        btest = []
        for source, target in cfg.transfers():
            rows = evaluation_rows(cfg, "test", source, target)
            y = load_dataset(cfg, target).phishing.to_numpy()[rows].astype(int)
            btest.append((source, target, y, load_scores(template, "test", source, target, rows)))
        for target in cfg.held_out:
            rows = held_out_rows(cfg, target)
            y = load_dataset(cfg, target).phishing.to_numpy()[rows].astype(int)
            for source in cfg.sources:
                if score_path(template, "test", source, target).exists():
                    btest.append((source, target, y, load_scores(template, "test", source, target, rows)))
        arms, c = platt_arms(name, bdev, btest, tau, C, clip)
        systems.update(arms)
        coefs.update(c)

    rec = [{"system": n, "source": s, "target": t, "held_out": t in cfg.held_out, **binary_metrics(y, p)}
           for n, cells in systems.items() for s, t, y, p in cells]
    df = pd.DataFrame(rec)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "calibration_cells.csv", index=False)
    means = df[~df.held_out].groupby("system", sort=False)[METRICS].mean().round(2)
    write_json(out / "calibration.json", {"platt": coefs, "test_means": means.to_dict(orient="index")})
    print(means.to_string())


if __name__ == "__main__":
    main()
