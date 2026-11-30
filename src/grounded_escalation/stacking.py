"""Logistic stacking of the detector and language-model judgements.

On escalated URLs the final score is

    sigma( a * logit(p_det) + b * logit(p_llm) + c ),

with (a, b, c) fitted on the escalated URLs of the development transfers.
Every development transfer receives the same total weight, so large target
sources do not dominate the fit. Non-escalated URLs keep the detector score.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p: np.ndarray, clip: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), clip, 1 - clip)
    return np.log(p / (1 - p))


def fit_stacker(parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], C: float = 1.0,
                clip: float = 1e-6) -> LogisticRegression:
    """``parts``: one (p_det, p_llm, y) triple of escalated URLs per development transfer."""
    X = np.concatenate([np.c_[logit(a, clip), logit(b, clip)] for a, b, _ in parts])
    Y = np.concatenate([y for _, _, y in parts])
    W = np.concatenate([np.full(len(y), 1.0 / max(1, len(y))) for _, _, y in parts])
    return LogisticRegression(C=C).fit(X, Y, sample_weight=W / W.mean())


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
