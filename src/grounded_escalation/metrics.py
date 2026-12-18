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


def holm(pvalues) -> np.ndarray:
    """Holm-adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype="float64")
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def target_bootstrap(diff: pd.Series, resamples: int = 10000, seed: int = 0) -> list:
    """95% interval of a mean difference when the test sets, not the transfers, are
    resampled: ``diff`` is indexed by (source, target); the mean over sources is
    taken per target and the targets are drawn with replacement."""
    per_target = diff.groupby(level="target").mean().to_numpy()
    rng = np.random.default_rng(seed)
    boot = per_target[rng.integers(0, len(per_target), (resamples, len(per_target)))].mean(1)
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def two_level_bootstrap(y_by_target: Dict[str, np.ndarray], preds: Dict[str, Dict[str, list]], ref: str,
                        resamples: int = 2000, seed: int = 0) -> Dict[str, dict]:
    """95% intervals of F1 and FPR differences (``ref`` minus every other system)
    when the test sets are resampled and, within each, the URLs (Poisson weights
    shared by all systems and sources).

    ``preds[system][target]`` is the list of probability arrays of the training
    sources for that target (NaN where a system has no score; counted as legitimate).
    """
    rng = np.random.default_rng(seed)
    targets, names = list(y_by_target), list(preds)
    bank = np.zeros((len(targets), resamples, len(names), 2))
    for t, target in enumerate(targets):
        y = y_by_target[target]
        pos = (y == 1).astype("float32")
        P = np.stack([np.nan_to_num(p, nan=0) >= 0.5 for n in names for p in preds[n][target]], 1).astype("float32")
        n_src = P.shape[1] // len(names)
        for s in range(0, resamples, 100):
            w = rng.poisson(1.0, (100, len(y))).astype("float32")
            tp, called = (w * pos) @ P, w @ P
            n_pos = (w * pos).sum(1)[:, None]
            n_neg = w.sum(1)[:, None] - n_pos
            f1 = 200 * tp / (called + n_pos)
            fpr = 100 * (called - tp) / n_neg
            bank[t, s:s + 100, :, 0] = f1.reshape(100, len(names), n_src).mean(2)
            bank[t, s:s + 100, :, 1] = fpr.reshape(100, len(names), n_src).mean(2)
    pick = rng.integers(0, len(targets), (resamples, len(targets)))
    draw = rng.integers(0, resamples, (resamples, len(targets)))
    boot = bank[pick, draw].mean(1)
    r = names.index(ref)
    return {n: {m: [float(x) for x in np.percentile(boot[:, r, k] - boot[:, a, k], [2.5, 97.5])]
                for k, m in enumerate(("f1", "fpr"))} for a, n in enumerate(names) if a != r}


def recall_specificity(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    q = np.asarray(p) >= 0.5
    y = np.asarray(y).astype(int)
    return {"recall": 100 * float(q[y == 1].mean()), "specificity": 100 * float((~q[y == 0]).mean()),
            "accuracy": 100 * float((q == (y == 1)).mean())}
