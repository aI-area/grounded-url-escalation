"""Ablation over the 15 test transfers.

Stage III rows change how the language model is used; Stage II rows keep a
subset of the readouts (detector only); Stage I rows compare encoders under the
same tree readout, averaged over the three seeds for the adapted encoders.

Prerequisites, in addition to the main pipeline:
    python scripts/train_encoder.py --objective supervised --seed {42,43,44}
    python scripts/encode_datasets.py --encoder supervised{42,43,44}
    python scripts/train_readouts.py --readout trees --encoder-family supervised --seed {42,43,44} --source {TR-1,TR-2,TR-3}
    python scripts/train_readouts.py --readout trees --encoder-family pretrained --seed 42 --source {TR-1,TR-2,TR-3}

Outputs ``results/ablation.csv`` (per transfer) and ``results/ablation.json`` (means).
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.evaluation import collect, fit_stackers
from grounded_escalation.metrics import METRICS, binary_metrics, paired_comparison
from grounded_escalation.stacking import combine
from grounded_escalation.utils import get_logger, load_predictions

log = get_logger("ablation")


def stage_two_three(cfg):
    tau, C, clip = cfg["gate"]["tau"], cfg["stacking"]["C"], cfg["stacking"]["clip"]
    stackers = fit_stackers(collect(cfg, "dev", tau), C, clip, cfg["stacking"].get("exclude_known_urls", True))
    rec = []
    for d in collect(cfg, "test", tau):
        det, esc, s = d["det"], d["esc"], d["scores"]
        url_only = d["llm"]["url_only"]
        variants = {
            "Full framework": combine(det, d["llm"]["grounded"], esc, stackers["grounded"], clip),
            "Stage III: LLM sees the URL only": combine(det, url_only, esc, stackers["url_only"], clip),
            "Stage III: URL-only LLM averaged with the detector": np.where(esc, (det + url_only) / 2, det),
            "Stage III: URL-only LLM replaces the detector": np.where(esc, url_only, det),
            "Stage III: without Stage III (detector only)": det,
            "Stage II: fine-tuned classifier only": s["finetune"],
            "Stage II: gradient-boosted trees only": s["trees"],
            "Stage II: corpus-memory vote only": s["memory"],
            "Stage II: without corpus memory": (s["finetune"] + s["trees"]) / 2,
        }
        for name, p in variants.items():
            rec.append({"variant": name, "seed": None, "source": d["source"], "target": d["target"],
                        **binary_metrics(d["y"], p)})
    return rec


def stage_one(cfg):
    rec = []
    encoders = [("Stage I: pairwise adaptation", "trees", cfg["encoder"]["seeds"]),
                ("Stage I: supervised fine-tuning on the corpus", "trees_supervised", cfg["encoder"]["seeds"]),
                ("Stage I: pre-trained encoder, no adaptation", "trees_pretrained", [cfg["encoder"]["seeds"][0]])]
    for name, readout, seeds in encoders:
        for seed in seeds:
            for source, target in cfg.transfers():
                path = cfg.prediction_file(readout, f"seed{seed}", "test", source, target)
                if not path.exists():
                    log.warning("missing %s; run the prerequisites listed in this script", path)
                    return []
                _, y, p = load_predictions(path)
                rec.append({"variant": name, "seed": seed, "source": source, "target": target, **binary_metrics(y, p)})
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev = cfg["evaluation"]
    df = pd.DataFrame(stage_two_three(cfg) + stage_one(cfg))
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ablation.csv", index=False)

    result = {}
    order = list(dict.fromkeys(df.variant))
    for name in order:
        g = df[df.variant == name]
        per_seed = g.groupby("seed", dropna=False)[METRICS].mean()
        result[name] = {**per_seed.mean().round(2).to_dict(),
                        "f1_sd_over_seeds": round(float(per_seed.f1.std(ddof=1)), 2) if len(per_seed) > 1 else None}
    stage1 = df[df.variant.str.startswith("Stage I:")]
    if len(stage1):
        cell = stage1.groupby(["variant", "source", "target"])[METRICS].mean()
        ours = cell.loc["Stage I: pairwise adaptation"]
        for other in ("Stage I: supervised fine-tuning on the corpus", "Stage I: pre-trained encoder, no adaptation"):
            result[f"contrastive vs {other[9:]}"] = paired_comparison(
                ours, cell.loc[other], ["f1", "ap"], ev["bootstrap_resamples"], ev["bootstrap_seed"])
    write_json(out / "ablation.json", result)
    table = pd.DataFrame({k: v for k, v in result.items() if k in order}).T
    print(table.to_string())


if __name__ == "__main__":
    main()
