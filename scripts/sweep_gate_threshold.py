"""Effect of the gate threshold tau on the external test sets.

For every tau the stacker is refitted on the escalated URLs of the development
transfers at that tau and applied to the test transfers. Thresholds up to the
configured one are supported, since every URL escalated at a smaller tau has
already been scored by the language model.

Outputs ``results/threshold_sweep.csv`` (means per LLM input and tau).
"""
import argparse

import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.evaluation import collect, stacker_parts
from grounded_escalation.metrics import METRICS, binary_metrics
from grounded_escalation.stacking import combine, fit_stacker

LABELS = {"url_only": "URL only", "grounded": "URL + retrieved examples"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40])
    a = ap.parse_args()
    cfg = load_config(a.config)
    C, clip = cfg["stacking"]["C"], cfg["stacking"]["clip"]
    if max(a.taus) > cfg["gate"]["tau"]:
        raise ValueError("thresholds cannot exceed the configured gate threshold")
    rec = []
    for d in collect(cfg, "test", 0.0):
        rec.append({"llm_input": "-- (detector only)", "tau": 0.0, "source": d["source"], "target": d["target"],
                    "escalated": 0.0, **binary_metrics(d["y"], d["det"])})
    for tau in a.taus:
        dev, test = collect(cfg, "dev", tau), collect(cfg, "test", tau)
        for mode, label in LABELS.items():
            stacker = fit_stacker(stacker_parts(dev, mode, cfg["stacking"].get("exclude_known_urls", True)), C, clip)
            for d in test:
                p = combine(d["det"], d["llm"][mode], d["esc"], stacker, clip)
                rec.append({"llm_input": label, "tau": tau, "source": d["source"], "target": d["target"],
                            "escalated": 100 * d["esc"].mean(), **binary_metrics(d["y"], p)})
    df = pd.DataFrame(rec)
    means = df.groupby(["llm_input", "tau"], sort=False)[METRICS + ["escalated"]].mean().round(2)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "threshold_sweep_cells.csv", index=False)
    means.to_csv(out / "threshold_sweep.csv")
    print(means.to_string())


if __name__ == "__main__":
    main()
