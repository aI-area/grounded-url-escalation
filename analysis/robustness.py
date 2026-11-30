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
from grounded_escalation.detector import escalation_mask
from grounded_escalation.framework import Detector, Retriever, load_stacker, release_gpu
from grounded_escalation.knowledge import LanguageModelJudge
from grounded_escalation.perturbations import FAMILIES, perturb
from grounded_escalation.stacking import combine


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
    tau, clip = cfg["gate"]["tau"], cfg["stacking"]["clip"]
    base = sample(cfg)
    variants = [base.assign(variant="original", purl=base.url)]
    for family in FAMILIES:
        variants.append(base.assign(variant=family, purl=[perturb(family, u, y, i)
                                                          for i, (u, y) in enumerate(zip(base.url, base.label))]))
    df = pd.concat(variants, ignore_index=True)
    urls = df.purl.astype(str).tolist()

    # 1. detectors, one training source at a time
    escalated_any = np.zeros(len(df), bool)
    for source in cfg.sources:
        detector = Detector(cfg, source)
        df[f"detector_{source}"] = detector.readouts(urls)["detector"]
        del detector
        release_gpu()
        escalated_any |= escalation_mask(df[f"detector_{source}"].to_numpy(), tau)

    # 2. evidence and 3. language model, once per distinct escalated URL
    unique = sorted(set(df.purl[escalated_any].astype(str)))
    retriever = Retriever(cfg)
    evidence = retriever.evidence(unique)
    del retriever
    release_gpu()
    p_llm = dict(zip(unique, LanguageModelJudge(cfg["llm"]).score(unique, evidence)["probability"]))
    llm = np.array([p_llm.get(u, 0.5) for u in urls])

    # 4. stacking
    stacker = load_stacker(cfg)
    for source in cfg.sources:
        p = df[f"detector_{source}"].to_numpy()
        df[f"final_{source}"] = combine(p, llm, escalation_mask(p, tau), stacker, clip)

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
