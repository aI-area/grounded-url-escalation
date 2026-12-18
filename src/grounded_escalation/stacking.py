"""Logistic stacking of the detector and language-model judgements.

On escalated URLs the final score is

    sigma( a * logit(p_det) + b * logit(p_llm) + c ),

with (a, b, c) fitted on the escalated URLs of the development transfers.
Every development transfer receives the same total weight, so large target
sources do not dominate the fit. Non-escalated URLs keep the detector score.

Development URLs that also occur in the corpus or in the training source are
left out of the fit (``exclude_known_urls`` in the configuration). Phishing
URLs are removed more often than legitimate ones, so the remaining rows of each
transfer are reweighted to the class share that transfer had before removal
(:func:`class_restoring_weights`).

The same weighting is used for the calibration baselines without a language
model (:func:`fit_platt`): Platt scaling of a detector score, either on the
escalated band only or on all URLs.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p: np.ndarray, clip: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), clip, 1 - clip)
    return np.log(p / (1 - p))


def class_restoring_weights(y: np.ndarray, use: np.ndarray, keep: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rows of ``use`` that are also in ``keep``, with weights that restore the class
    share the rows of ``use`` had before removal. The weights sum to one."""
    y = np.asarray(y).astype(int)
    use, keep = np.asarray(use, bool), np.asarray(keep, bool)
    rows = use & keep
    q = y[use].mean() if use.any() else 0.5
    n_pos, n_neg = int((y[rows] == 1).sum()), int((y[rows] == 0).sum())
    w = np.where(y[rows] == 1, q / max(1, n_pos), (1 - q) / max(1, n_neg))
    return rows, w / w.sum() if w.sum() > 0 else w


def _weights(part: tuple) -> np.ndarray:
    """Weights of one transfer: the given ones, or equal weights; total weight one."""
    y = part[-2] if len(part) == 4 else part[-1]
    w = np.asarray(part[-1], dtype="float64") if len(part) == 4 else np.ones(len(y))
    return w / max(w.sum(), 1e-12)


def fit_stacker(parts: Sequence[tuple], C: float = 1.0, clip: float = 1e-6) -> LogisticRegression:
    """``parts``: one (p_det, p_llm, y) or (p_det, p_llm, y, weight) tuple of escalated
    URLs per development transfer. Every transfer receives the same total weight."""
    X = np.concatenate([np.c_[logit(p[0], clip), logit(p[1], clip)] for p in parts])
    Y = np.concatenate([p[2] for p in parts])
    W = np.concatenate([_weights(p) for p in parts])
    return LogisticRegression(C=C, max_iter=1000).fit(X, Y, sample_weight=W / W.mean())


def fit_platt(parts: Sequence[tuple], C: float = 1.0, clip: float = 1e-6) -> LogisticRegression:
    """Platt scaling of a detector score. ``parts``: one (p, y) or (p, y, weight)
    tuple per development transfer; every transfer receives the same total weight."""
    X = np.concatenate([logit(p[0], clip)[:, None] for p in parts])
    Y = np.concatenate([p[1] for p in parts])
    W = np.concatenate([np.asarray(p[2], dtype="float64") / max(np.sum(p[2]), 1e-12) if len(p) == 3
                        else np.full(len(p[1]), 1.0 / max(1, len(p[1]))) for p in parts])
    return LogisticRegression(C=C, max_iter=1000).fit(X, Y, sample_weight=W / W.mean())


def apply_platt(p: np.ndarray, model: LogisticRegression, band: np.ndarray | None = None,
                clip: float = 1e-6) -> np.ndarray:
    """Recalibrated scores; with ``band`` only those URLs are changed (band-only Platt scaling)."""
    out = np.asarray(p, dtype="float64").copy()
    m = np.ones(len(out), bool) if band is None else np.asarray(band, bool)
    if m.any():
        out[m] = model.predict_proba(logit(out[m], clip)[:, None])[:, 1]
    return out


def combine(p_det: np.ndarray, p_llm: np.ndarray, escalated: np.ndarray, stacker: LogisticRegression,
            clip: float = 1e-6) -> np.ndarray:
    out = np.asarray(p_det, dtype="float64").copy()
    if escalated.any():
        X = np.c_[logit(p_det[escalated], clip), logit(p_llm[escalated], clip)]
        out[escalated] = stacker.predict_proba(X)[:, 1]
    return out


def coefficients(stacker: LogisticRegression) -> dict:
    return {"a_detector": float(stacker.coef_[0][0]), "b_llm": float(stacker.coef_[0][1]),
            "c_intercept": float(stacker.intercept_[0])}
