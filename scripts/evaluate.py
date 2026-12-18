"""Fit the stacker on the development transfers and evaluate on the 15 test transfers.

Development results are cross-fitted: the stacker applied to one development
transfer is fitted on the other five. The final stacker, fitted on all six
development transfers, is applied unchanged to the external test sets, which
play no part in any fit or selection.

Development URLs that also occur in the corpus training split or in the
training source are left out of the fits, with class-restoring weights
(``stacking.exclude_known_urls``); development metrics are computed on the
remaining rows. ``--all-development-rows`` fits on every development row
instead and writes to ``results/all_development_rows``.

Outputs (below ``work_dir/results``):
  dev_cells.csv, test_cells.csv   per-transfer metrics of every system
  summary.json                    means, LLM accuracy on escalated URLs, coefficients
  stacker.json                    coefficients of the final (grounded) stacker
and final probabilities in ``predictions/<system>/final/test``.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import corpus_domains, load_dataset
from grounded_escalation.evaluation import collect, stacker_parts
from grounded_escalation.metrics import METRICS, binary_metrics, recall_specificity
from grounded_escalation.stacking import coefficients, combine, fit_stacker
from grounded_escalation.utils import get_logger, save_predictions

log = get_logger("evaluate")
MODES = {"url_only": "Proposed, URL-only LLM", "grounded": "Proposed"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--all-development-rows", action="store_true",
                    help="calibrate on all development rows, including URLs that occur in the corpus or the source")
    ap.add_argument("--tau", type=float, default=None,
                    help="smaller gate threshold for the cost analysis (must not exceed the configured one, "
                         "whose escalated URLs have already been scored)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tau = cfg["gate"]["tau"] if a.tau is None else a.tau
    if tau > cfg["gate"]["tau"]:
        raise ValueError("--tau cannot exceed the configured gate threshold")
    C, clip = cfg["stacking"]["C"], cfg["stacking"]["clip"]
    excl = cfg["stacking"].get("exclude_known_urls", True) and not a.all_development_rows
    final = a.tau is None and excl
    out = cfg.results_dir()
    if a.tau is not None:
        out = out / f"tau_{tau:.2f}"
    if not excl:
        out = out / "all_development_rows"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"tau": tau, "exclude_known_urls": bool(excl)}

    # ---------------------------------------------------------------- development
    dev = collect(cfg, "dev", tau)
    if not excl:
        for d in dev:
            d["keep"] = np.ones(len(d["y"]), bool)
    summary["dev_rows"] = {f"{d['source']} -> {d['target']}": {
        "rows": len(d["y"]), "kept": int(d["keep"].sum()), "escalated": int(d["esc"].sum()),
        "escalated_kept": int((d["esc"] & d["keep"]).sum()),
        "escalated_phishing_share": float(d["y"][d["esc"]].mean()) if d["esc"].any() else None,
        "escalated_kept_phishing_share": float(d["y"][d["esc"] & d["keep"]].mean()) if (d["esc"] & d["keep"]).any() else None,
    } for d in dev}
    rec, stackers = [], {}
    for m, system in MODES.items():
        parts = stacker_parts(dev, m, excl)
        for n, d in enumerate(dev):
            if not d["keep"].any():
                continue
            held_out = fit_stacker([x for k, x in enumerate(parts) if k != n], C, clip)
            p = combine(d["det"], d["llm"][m], d["esc"], held_out, clip)
            rec.append({"system": system, "source": d["source"], "target": d["target"],
                        **binary_metrics(d["y"][d["keep"]], p[d["keep"]])})
        stackers[m] = fit_stacker(parts, C, clip)
        yy = np.concatenate([p[2] for p in parts])
        summary[f"dev_llm_on_escalated_{m}"] = recall_specificity(yy, np.concatenate([p[1] for p in parts]))
    for d in dev:
        if d["keep"].any():
            rec.append({"system": "Proposed, detector only", "source": d["source"], "target": d["target"],
                        **binary_metrics(d["y"][d["keep"]], d["det"][d["keep"]])})
    dev_cells = pd.DataFrame(rec)
    dev_cells.to_csv(out / "dev_cells.csv", index=False)
    summary["dev_means"] = dev_cells.groupby("system")[METRICS].mean().round(3).to_dict(orient="index")
    summary["stackers"] = {m: coefficients(s) for m, s in stackers.items()}
    write_json(out / "stacker.json", coefficients(stackers["grounded"]))

    # ---------------------------------------------------------------- test
    test = collect(cfg, "test", tau)
    seen = corpus_domains(cfg)
    rec = []
    for d in test:
        dom = load_dataset(cfg, d["target"]).domain.astype(str).to_numpy()[d["rows"]]
        unseen = ~pd.Series(dom).isin(seen).to_numpy()
        systems = {"Proposed, detector only": d["det"]}
        for m, system in MODES.items():
            systems[system] = combine(d["det"], d["llm"][m], d["esc"], stackers[m], clip)
        for system, p in systems.items():
            rec.append({"system": system, "subset": "all", "source": d["source"], "target": d["target"],
                        "escalated": 100 * d["esc"].mean(), **binary_metrics(d["y"], p)})
            rec.append({"system": system, "subset": "domain not in corpus", "source": d["source"],
                        "target": d["target"], "n": int(unseen.sum()), **binary_metrics(d["y"][unseen], p[unseen])})
            if final:
                tag = {"Proposed": "grounded", "Proposed, URL-only LLM": "url_only",
                       "Proposed, detector only": "detector"}[system]
                save_predictions(cfg.prediction_file(tag, "final", "test", d["source"], d["target"]),
                                 d["rows"], d["y"], p)
    test_cells = pd.DataFrame(rec)
    test_cells.to_csv(out / "test_cells.csv", index=False)
    for m in MODES:
        yy = np.concatenate([d["y"][d["esc"]] for d in test])
        summary[f"test_llm_on_escalated_{m}"] = recall_specificity(yy, np.concatenate([d["llm"][m][d["esc"]] for d in test]))
    means = test_cells.groupby(["subset", "system"])[METRICS + ["escalated"]].mean().round(3)
    summary["test_means"] = {f"{k[0]} | {k[1]}": v for k, v in means.to_dict(orient="index").items()}
    write_json(out / "summary.json", summary)
    log.info("\n%s", means.to_string())


if __name__ == "__main__":
    main()
