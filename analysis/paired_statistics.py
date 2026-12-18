"""Paired comparison of the proposed framework with every baseline over the 15 transfers.

Inputs are per-transfer metric tables with columns
``system, source, target, f1, ap, auc, fpr, r1``: the ``test_cells.csv``
written by ``scripts/evaluate.py`` and the equal-data baseline table written
by ``baselines/evaluate_baselines.py`` (further tables with ``--extra-cells``,
for example a calibrated baseline or ExpertFusion).

For every metric: the mean difference, a bootstrap interval over transfers, a
bootstrap interval over the five test sets (the transfers share sources and
targets, so the first interval understates the uncertainty), the Wilcoxon
signed-rank p-value with Holm correction over the baselines, and the number
of transfers won. With ``--predictions NAME=TEMPLATE`` for every baseline,
F1 and FPR also receive a two-level interval (test sets, then URLs within a
test set); the framework's own predictions are read from ``outputs``.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import load_dataset
from grounded_escalation.metrics import METRICS, holm, paired_comparison, target_bootstrap, two_level_bootstrap
from grounded_escalation.predictions import load_scores, parse_systems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baselines", required=True, help="baseline cells CSV (equal-data arm)")
    ap.add_argument("--extra-cells", nargs="*", default=[], help="further cells CSVs with a system column")
    ap.add_argument("--system", default="Proposed")
    ap.add_argument("--predictions", action="append", default=[], metavar="NAME=TEMPLATE",
                    help="per-URL test scores of a baseline, for the two-level bootstrap")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev = cfg["evaluation"]
    ours = pd.read_csv(cfg.results_dir() / "test_cells.csv")
    ours = ours[(ours.subset == "all") & (ours.system == a.system)].set_index(["source", "target"])[METRICS]
    base = pd.read_csv(a.baselines)
    if "arm" in base:
        base = base[base.arm == "equal_data"]
    base = pd.concat([base] + [pd.read_csv(f) for f in a.extra_cells], ignore_index=True)
    stats, means = {}, {a.system: ours.mean().round(3).to_dict()}
    for name, g in base.groupby("system", sort=False):
        g = g.set_index(["source", "target"])[METRICS]
        means[name] = g.mean().round(3).to_dict()
        stats[name] = paired_comparison(ours, g, METRICS, ev["bootstrap_resamples"], ev["bootstrap_seed"])
        for m in METRICS:
            diff = (ours[m] - g.reindex(ours.index)[m])
            stats[name][m]["target_ci95"] = target_bootstrap(diff, ev["bootstrap_resamples"], ev["bootstrap_seed"])

    names = list(stats)
    for m in METRICS:
        adjusted = holm([stats[n][m]["wilcoxon_p"] for n in names])
        for n, p in zip(names, adjusted):
            stats[n][m]["wilcoxon_p_holm"] = float(p)

    systems = parse_systems(a.predictions)
    if systems:
        y, preds = {}, {a.system: {}}
        for t in cfg.targets:
            d = load_dataset(cfg, t)
            rows = d.row_id.to_numpy()
            y[t] = d.phishing.to_numpy().astype(int)
            preds[a.system][t] = [np.load(cfg.prediction_file("grounded", "final", "test", s, t))["probability"]
                                  for s in cfg.sources]
            for n, template in systems.items():
                preds.setdefault(n, {})[t] = [load_scores(template, "test", s, t, rows, missing=np.nan)
                                              for s in cfg.sources]
        for n, ci in two_level_bootstrap(y, preds, a.system, resamples=2000, seed=ev["bootstrap_seed"]).items():
            for m, v in ci.items():
                stats.setdefault(n, {}).setdefault(m, {})["two_level_ci95"] = v

    write_json(cfg.results_dir() / "paired_statistics.json", {"means": means, "comparisons": stats})
    table = pd.DataFrame(means).T.sort_values("f1", ascending=False)
    for col, key in (("f1_diff_ci95", "ci95"), ("f1_target_ci95", "target_ci95"), ("f1_p_holm", "wilcoxon_p_holm"),
                     ("f1_wins", "wins")):
        table[col] = [None if s not in stats or "f1" not in stats[s] or key not in stats[s]["f1"]
                      else stats[s]["f1"][key] for s in table.index]
    print(table.to_string())


if __name__ == "__main__":
    main()
