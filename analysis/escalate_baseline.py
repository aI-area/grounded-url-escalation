"""Stage III attached to another detector (a published baseline).

The baseline's own scores replace the Stage II detector; the gate, evidence
retrieval, prompts, language model and stacking rule are unchanged, and the
stacker is fitted on the baseline's own development rows with the weights of
the final calibration. Steps:

    python scripts/retrieve_evidence.py --split dev  --detector NAME=TEMPLATE
    python scripts/retrieve_evidence.py --split test --detector NAME=TEMPLATE
    python scripts/score_with_llm.py --split dev  --mode grounded --prompts NAME   (and --mode url_only)
    python scripts/score_with_llm.py --split test --mode grounded --prompts NAME   (and --mode url_only)
    python analysis/escalate_baseline.py --baseline NAME=TEMPLATE

Language model scores already computed for the framework are reused; only
URLs escalated by the baseline alone are scored in the steps above. Arms: the
baseline alone, with band-only Platt scaling, with the URL-only LLM and with
the retrieval-grounded LLM. Outputs ``results/escalation_<NAME>_cells.csv``
and ``results/escalation_<NAME>.json`` (means and paired comparison with the
framework).
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import calibration_keep, evaluation_rows, load_dataset
from grounded_escalation.detector import escalation_mask
from grounded_escalation.metrics import METRICS, binary_metrics, paired_comparison
from grounded_escalation.predictions import load_scores
from grounded_escalation.stacking import (apply_platt, class_restoring_weights, coefficients, combine, fit_platt,
                                          fit_stacker)

MODES = {"url_only": "URL-only LLM", "grounded": "retrieval-grounded LLM"}


def llm_lookup(cfg, mode, split, name):
    d = cfg.llm_dir()
    frames = [pd.read_csv(d / f"{mode}_{split}.csv")]
    extra = d / f"{mode}_{split}_{name}.csv"
    if extra.exists():
        frames.append(pd.read_csv(extra))
    df = pd.concat(frames, ignore_index=True)
    return {(s, int(i)): p for s, i, p in zip(df.set, df["index"], df.p_llm)}


def cells(cfg, split, template, name, tau):
    look = {m: llm_lookup(cfg, m, split, name) for m in MODES}
    it = cfg.pairs if split == "dev" else list(cfg.transfers())
    out = []
    for source, target in it:
        rows = evaluation_rows(cfg, split, source, target)
        y = load_dataset(cfg, target).phishing.to_numpy()[rows].astype(int)
        p = load_scores(template, split, source, target, rows)
        esc = escalation_mask(p, tau)
        llm = {}
        for m in MODES:
            q = np.array([look[m].get((target, int(r)), np.nan) for r in rows])
            if np.isnan(q[esc]).any():
                raise ValueError(f"missing {m} scores for {source} -> {target}; run the steps in the docstring")
            llm[m] = np.nan_to_num(q, nan=0.5)
        keep = calibration_keep(cfg, source, target, rows) if split == "dev" else None
        out.append({"source": source, "target": target, "y": y, "p": p, "esc": esc, "llm": llm, "keep": keep})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baseline", required=True, metavar="NAME=TEMPLATE")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tau, C, clip = cfg["gate"]["tau"], cfg["stacking"]["C"], cfg["stacking"]["clip"]
    name, template = a.baseline.split("=", 1)
    dev, test = cells(cfg, "dev", template, name, tau), cells(cfg, "test", template, name, tau)

    fits = {}
    w = [class_restoring_weights(d["y"], d["esc"], d["keep"]) for d in dev]
    fits["platt"] = fit_platt([(d["p"][r], d["y"][r], ww) for d, (r, ww) in zip(dev, w)], C, clip)
    for m in MODES:
        fits[m] = fit_stacker([(d["p"][r], d["llm"][m][r], d["y"][r], ww) for d, (r, ww) in zip(dev, w)], C, clip)

    rec = []
    for d in test:
        arms = {name: d["p"], f"{name}, band-only Platt": apply_platt(d["p"], fits["platt"], d["esc"], clip)}
        for m, label in MODES.items():
            arms[f"{name} + {label}"] = combine(d["p"], d["llm"][m], d["esc"], fits[m], clip)
        z = np.load(cfg.prediction_file("grounded", "final", "test", d["source"], d["target"]))
        arms["Proposed"] = z["probability"]
        for arm, p in arms.items():
            rec.append({"system": arm, "source": d["source"], "target": d["target"],
                        "escalated": 100 * d["esc"].mean(), **binary_metrics(d["y"], p)})
    df = pd.DataFrame(rec)
    out = cfg.results_dir()
    df.to_csv(out / f"escalation_{name}_cells.csv", index=False)
    means = df.groupby("system", sort=False)[METRICS + ["escalated"]].mean().round(2)
    ev = cfg["evaluation"]
    ours = df[df.system == "Proposed"].set_index(["source", "target"])[METRICS]
    comp = {s: paired_comparison(ours, g.set_index(["source", "target"])[METRICS], METRICS,
                                 ev["bootstrap_resamples"], ev["bootstrap_seed"])
            for s, g in df[df.system != "Proposed"].groupby("system", sort=False)}
    gain = df.pivot_table(index=["source", "target"], columns="system", values="f1")
    write_json(out / f"escalation_{name}.json", {
        "means": means.to_dict(orient="index"),
        "stackers": {m: coefficients(fits[m]) for m in MODES},
        "grounded_minus_alone_f1_wins": int((gain[f"{name} + {MODES['grounded']}"] > gain[name]).sum()),
        "framework_against": comp})
    print(means.to_string())


if __name__ == "__main__":
    main()
