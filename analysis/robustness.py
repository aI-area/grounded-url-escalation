"""Robustness to label-preserving URL perturbations.

1,000 phishing and 1,000 legitimate URLs are sampled from the pooled external
test sets; every perturbation family is applied to each URL, and the detector
alone and the full framework of every training source score the originals and
the variants. The attack success rate is the share of phishing URLs detected in
their original form that are missed after the perturbation.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.data import load_dataset
from grounded_escalation.framework import score_sources
from grounded_escalation.perturbations import FAMILIES, perturb


def sample(cfg, per_class=1000, seed=0):
    frames = []
    for t in cfg.targets:
        d = load_dataset(cfg, t)
        frames.append(pd.DataFrame({"set": t, "url": d.url.astype(str).to_numpy(),
                                    "label": d.phishing.to_numpy().astype(int)}))
    pool = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(seed)
    picks = [pool[pool.label == c].iloc[rng.choice(int((pool.label == c).sum()), per_class, replace=False)]
             for c in (1, 0)]
    return pd.concat(picks, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    base = sample(cfg)
    variants = [base.assign(variant="original", purl=base.url)]
    for family in FAMILIES:
        variants.append(base.assign(variant=family, purl=[perturb(family, u, y, i)
                                                          for i, (u, y) in enumerate(zip(base.url, base.label))]))
    df = pd.concat(variants, ignore_index=True)
    urls = df.purl.astype(str).tolist()

    scores = score_sources(cfg, urls)
    for source in cfg.sources:
        df[f"detector_{source}"] = scores[f"detector_{source}"]
        df[f"final_{source}"] = scores[f"grounded_{source}"]

    rec = []
    original = df[df.variant == "original"].reset_index(drop=True)
    for variant, g in df.groupby("variant", sort=False):
        g = g.reset_index(drop=True)
        y = g.label.to_numpy()
        for source in cfg.sources:
            for system in ("detector", "final"):
                col = f"{system}_{source}"
                q, q0 = g[col].to_numpy() >= 0.5, original[col].to_numpy() >= 0.5
                tp, fp, fn = (q & (y == 1)).sum(), (q & (y == 0)).sum(), (~q & (y == 1)).sum()
                rec.append({"variant": variant, "source": source, "system": system,
                            "recall": 100 * q[y == 1].mean(), "fpr": 100 * q[y == 0].mean(),
                            "f1": 100 * 2 * tp / max(1, 2 * tp + fp + fn),
                            "attack_success": 100 * float((q0 & ~q & (y == 1)).sum() / max(1, (q0 & (y == 1)).sum())),
                            "changed_share": 100 * float((g.purl != g.url).mean())})
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "robustness_scores.csv", index=False)
    cells = pd.DataFrame(rec)
    cells.to_csv(out / "robustness_cells.csv", index=False)
    means = cells.groupby(["variant", "system"], sort=False)[
        ["recall", "fpr", "f1", "attack_success", "changed_share"]].mean().round(2)
    means.to_csv(out / "robustness_means.csv")
    print(means.to_string())


if __name__ == "__main__":
    main()
