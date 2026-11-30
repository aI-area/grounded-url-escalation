"""Design selection on the six development transfers (no external test data).

Stage II: the readout combination is chosen by mean average precision. Among
the candidates within 0.10 AP points of the best, the least expensive is
selected (cost order: fine-tuned only < fine-tuned + memory < fine-tuned +
trees < all three readouts).

Stage III, on the selected detector, with cross-fitted stackers:
  * logistic stacking replaces averaging if it raises F1 without lowering AP by
    more than 0.10 points relative to the detector and without raising the FPR
    above the detector's;
  * the retrieval-grounded LLM replaces the URL-only LLM if it raises F1
    without lowering AP by more than 0.10 points and without raising the FPR by
    more than 0.25 points.

Outputs ``results/dev_selection.csv`` and ``results/dev_selection.json``.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.evaluation import collect, stacker_parts
from grounded_escalation.metrics import binary_metrics
from grounded_escalation.stacking import combine, fit_stacker

DETECTORS = {
    "Fine-tuned readout only": lambda s: s["finetune"],
    "Fine-tuned + corpus memory": lambda s: (s["finetune"] + s["memory"]) / 2,
    "Fine-tuned + boosted trees": lambda s: (s["finetune"] + s["trees"]) / 2,
    "Fine-tuned + boosted trees + corpus memory": lambda s: (s["finetune"] + s["trees"] + s["memory"]) / 3,
}
COLUMNS = ["f1", "ap", "fpr", "r1"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tau, C, clip = cfg["gate"]["tau"], cfg["stacking"]["C"], cfg["stacking"]["clip"]
    dev = collect(cfg, "dev", tau)
    rec = []

    # ---------------------------------------------------------------- Stage II
    for name, fn in DETECTORS.items():
        for d in dev:
            rec.append({"block": "Stage II detector", "design": name, "source": d["source"], "target": d["target"],
                        **binary_metrics(d["y"], fn(d["scores"]))})
    df = pd.DataFrame(rec)
    det_means = df.groupby("design")[COLUMNS].mean()
    best_ap = det_means.ap.max()
    detector = next(n for n in DETECTORS if det_means.loc[n, "ap"] >= best_ap - 0.10)

    # ---------------------------------------------------------------- Stage III on the selected detector
    stage3 = {}
    parts = {m: stacker_parts(dev, m) for m in ("url_only", "grounded")}
    for n, d in enumerate(dev):
        det, esc = d["det"], d["esc"]
        held = {m: fit_stacker([x for k, x in enumerate(parts[m]) if k != n], C, clip) for m in parts}
        variants = {
            "URL-only LLM, averaging": np.where(esc, (det + d["llm"]["url_only"]) / 2, det),
            "URL-only LLM, logistic stacking": combine(det, d["llm"]["url_only"], esc, held["url_only"], clip),
            "Retrieval-grounded LLM, logistic stacking": combine(det, d["llm"]["grounded"], esc, held["grounded"], clip),
        }
        for name, p in variants.items():
            rec.append({"block": "Stage III", "design": name, "source": d["source"], "target": d["target"],
                        **binary_metrics(d["y"], p)})
    df = pd.DataFrame(rec)
    means = df.groupby(["block", "design"], sort=False)[COLUMNS].mean()
    det_ref = means.loc[("Stage II detector", detector)]
    avg = means.loc[("Stage III", "URL-only LLM, averaging")]
    stk = means.loc[("Stage III", "URL-only LLM, logistic stacking")]
    grd = means.loc[("Stage III", "Retrieval-grounded LLM, logistic stacking")]
    stacking_rule = {"f1_above_averaging": bool(stk.f1 > avg.f1), "ap_within_0.10_of_detector": bool(stk.ap >= det_ref.ap - 0.10),
                     "fpr_not_above_detector": bool(stk.fpr <= det_ref.fpr)}
    grounding_rule = {"f1_above_url_only": bool(grd.f1 > stk.f1), "ap_within_0.10_of_url_only": bool(grd.ap >= stk.ap - 0.10),
                      "fpr_within_0.25_of_url_only": bool(grd.fpr <= stk.fpr + 0.25)}
    fusion = "logistic stacking" if all(stacking_rule.values()) else "averaging"
    knowledge = "retrieval-grounded" if all(grounding_rule.values()) else "URL only"

    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dev_selection.csv", index=False)
    write_json(out / "dev_selection.json", {
        "means": {f"{b} | {n}": v for (b, n), v in means.round(3).to_dict(orient="index").items()},
        "selected_detector": detector, "stacking_rule": stacking_rule, "selected_fusion": fusion,
        "grounding_rule": grounding_rule, "selected_llm_input": knowledge,
    })
    print(means.round(2).to_string())
    print(f"\nselected: {detector}; {knowledge} LLM with {fusion}")
    if detector != "Fine-tuned + boosted trees + corpus memory":
        print("note: retrieve_evidence.py, score_with_llm.py and evaluate.py use the three-readout detector")


if __name__ == "__main__":
    main()
