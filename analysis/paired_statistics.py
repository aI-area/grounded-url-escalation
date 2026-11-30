"""Paired comparison of the proposed framework with every baseline over the 15 transfers.

Inputs are per-transfer metric tables with columns
``system, source, target, f1, ap, auc, fpr, r1``: the ``test_cells.csv``
written by ``scripts/evaluate.py`` and the equal-data baseline
table written by ``baselines/evaluate_baselines.py``.
"""
import argparse

import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.metrics import METRICS, paired_comparison


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baselines", required=True, help="baseline cells CSV (equal-data arm)")
    ap.add_argument("--system", default="Proposed")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev = cfg["evaluation"]
    ours = pd.read_csv(cfg.results_dir() / "test_cells.csv")
    ours = ours[(ours.subset == "all") & (ours.system == a.system)].set_index(["source", "target"])[METRICS]
    base = pd.read_csv(a.baselines)
    if "arm" in base:
        base = base[base.arm == "equal_data"]
    stats, means = {}, {a.system: ours.mean().round(3).to_dict()}
    for name, g in base.groupby("system"):
        g = g.set_index(["source", "target"])[METRICS]
        means[name] = g.mean().round(3).to_dict()
        stats[name] = paired_comparison(ours, g, METRICS, ev["bootstrap_resamples"], ev["bootstrap_seed"])
    write_json(cfg.results_dir() / "paired_statistics.json", {"means": means, "comparisons": stats})
    table = pd.DataFrame(means).T.sort_values("f1", ascending=False)
    table["f1_diff_ci95"] = [None if s == a.system else stats[s]["f1"]["ci95"] for s in table.index]
    table["f1_wilcoxon_p"] = [None if s == a.system else stats[s]["f1"]["wilcoxon_p"] for s in table.index]
    table["f1_wins"] = [None if s == a.system else stats[s]["f1"]["wins"] for s in table.index]
    print(table.to_string())


if __name__ == "__main__":
    main()
