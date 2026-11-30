"""Evaluation metrics and paired statistics across the 15 transfers."""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

METRICS = ["f1", "ap", "auc", "fpr", "r1"]


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """F1 and false-positive rate at the threshold, average precision, ROC AUC and
    recall at an empirical false-positive rate of at most 1% (all in percent)."""
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype="float64")
    q = p >= threshold
    tp = int((q & (y == 1)).sum())
    fp = int((q & (y == 0)).sum())
    fn = int((~q & (y == 1)).sum())
    out = {"f1": 100 * 2 * tp / max(1, 2 * tp + fp + fn),
           "fpr": 100 * fp / max(1, int((y == 0).sum()))}
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        out.update(ap=100 * average_precision_score(y, p), auc=100 * roc_auc_score(y, p),
                   r1=100 * float(tpr[fpr <= 0.01].max()))
    else:
        out.update(ap=np.nan, auc=np.nan, r1=np.nan)
    return out


def paired_comparison(ours: pd.DataFrame, other: pd.DataFrame, metrics: Iterable[str] = METRICS,
                      resamples: int = 10000, seed: int = 0) -> Dict[str, dict]:
    """Per-metric paired comparison over aligned transfers.

    Both frames are indexed by (source, target). Reports the mean difference,
    a percentile bootstrap 95% interval over transfers, the two-sided Wilcoxon
    signed-rank p-value and the number of transfers won (lower is better for FPR).
    """
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    ours, other = ours.sort_index(), other.sort_index()
    if not ours.index.equals(other.index):
        raise ValueError("cells are not aligned")
    n = len(ours)
    result = {}
    for m in metrics:
        d = (ours[m] - other[m]).to_numpy()
        boot = np.array([rng.choice(d, n, replace=True).mean() for _ in range(resamples)])
        result[m] = {
            "mean_difference": float(d.mean()),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
            "wins": int((d < 0).sum() if m == "fpr" else (d > 0).sum()),
            "cells": int(n),
        }
    return result


def recall_specificity(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    q = np.asarray(p) >= 0.5
    y = np.asarray(y).astype(int)
    return {"recall": 100 * float(q[y == 1].mean()), "specificity": 100 * float((~q[y == 0]).mean()),
            "accuracy": 100 * float((q == (y == 1)).mean())}
