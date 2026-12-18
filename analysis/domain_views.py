"""Results by coverage of the registered domain and with dominant domains capped.

* Registered domain absent from / present in the corpus: per-transfer metrics
  of the framework, its URL-only variant and the detector, with the paired
  comparison of the framework against the other two in each subset.
* At most ten URLs per registered domain: five random draws per test set
  (seed 0); metrics per transfer, averaged over the draws.

Further systems can be added with ``--system NAME=TEMPLATE`` (test scores).
Outputs ``results/domain_coverage_cells.csv``, ``results/domain_coverage.json``
and ``results/domain_cap_cells.csv``.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import corpus_domains, load_dataset
from grounded_escalation.metrics import METRICS, binary_metrics, paired_comparison, target_bootstrap
from grounded_escalation.predictions import load_scores, parse_systems
from grounded_escalation.utils import load_predictions

OURS = {"Proposed": "grounded", "Proposed, URL-only LLM": "url_only", "Proposed, detector only": "detector"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--system", action="append", default=[], metavar="NAME=TEMPLATE")
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--draws", type=int, default=5)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev = cfg["evaluation"]
    seen = corpus_domains(cfg)
    extra = parse_systems(a.system)
    data = {t: load_dataset(cfg, t) for t in cfg.targets}
    preds = {}
    for source, target in cfg.transfers():
        for name, tag in OURS.items():
            preds[(name, source, target)] = load_predictions(cfg.prediction_file(tag, "final", "test", source, target))[2]
        for name, template in extra.items():
            preds[(name, source, target)] = load_scores(template, "test", source, target,
                                                        data[target].row_id.to_numpy(), missing=np.nan)
    systems = list(OURS) + list(extra)

    rec = []
    for source, target in cfg.transfers():
        d = data[target]
        y = d.phishing.to_numpy().astype(int)
        absent = ~d.domain.astype(str).isin(seen).to_numpy()
        for subset, m in (("absent", absent), ("present", ~absent)):
            for name in systems:
                p = preds[(name, source, target)]
                k = m & ~np.isnan(p)
                rec.append({"domain": subset, "system": name, "source": source, "target": target,
                            "rows": int(k.sum()), **binary_metrics(y[k], p[k])})
    cov = pd.DataFrame(rec)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    cov.to_csv(out / "domain_coverage_cells.csv", index=False)
    comp = {}
    for subset, g in cov.groupby("domain"):
        ours = g[g.system == "Proposed"].set_index(["source", "target"])[METRICS]
        for other in ("Proposed, URL-only LLM", "Proposed, detector only"):
            o = g[g.system == other].set_index(["source", "target"])[METRICS]
            c = paired_comparison(ours, o, METRICS, ev["bootstrap_resamples"], ev["bootstrap_seed"])
            for m in METRICS:
                c[m]["target_ci95"] = target_bootstrap(ours[m] - o[m], ev["bootstrap_resamples"], ev["bootstrap_seed"])
            comp[f"{subset} | Proposed minus {other}"] = c
    write_json(out / "domain_coverage.json", {
        "means": {f"{k[0]} | {k[1]}": v for k, v in
                  cov.groupby(["domain", "system"], sort=False)[METRICS].mean().round(3).to_dict(orient="index").items()},
        "comparisons": comp})

    rng = np.random.default_rng(0)
    rec = []
    for draw in range(a.draws):
        for target, d in data.items():
            dom = d.domain.astype(str).to_numpy()
            order = rng.permutation(len(dom))
            keep = np.zeros(len(dom), bool)
            keep[order[(pd.Series(dom[order]).groupby(dom[order]).cumcount() < a.cap).to_numpy()]] = True
            y = d.phishing.to_numpy().astype(int)
            for source in cfg.sources:
                for name in systems:
                    p = preds[(name, source, target)]
                    k = keep & ~np.isnan(p)
                    rec.append({"draw": draw, "system": name, "source": source, "target": target,
                                "rows": int(k.sum()), **binary_metrics(y[k], p[k])})
    cap = pd.DataFrame(rec)
    cap.to_csv(out / "domain_cap_cells.csv", index=False)
    print(cov.groupby(["domain", "system"], sort=False)[METRICS].mean().round(2).to_string())
    print(cap.groupby("system", sort=False)[METRICS].mean().round(2).to_string())


if __name__ == "__main__":
    main()
