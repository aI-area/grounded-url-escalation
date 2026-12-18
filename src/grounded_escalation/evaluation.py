"""Shared evaluation logic: assemble detector and language model scores per
transfer and fit the stackers on the development transfers."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import Config
from .data import calibration_keep
from .detector import cells, escalation_mask
from .stacking import class_restoring_weights, fit_stacker

LLM_MODES = ("url_only", "grounded")


def llm_scores(cfg: Config, mode: str, split: str) -> Dict[tuple, float]:
    df = pd.read_csv(cfg.llm_dir() / f"{mode}_{split}.csv")
    return {(s, int(i)): p for s, i, p in zip(df.set, df["index"], df.p_llm)}


def collect(cfg: Config, split: str, tau: float) -> List[dict]:
    """Per-transfer rows, labels, readout scores, escalation mask and language
    model scores (0.5 where a URL was not escalated)."""
    look = {m: llm_scores(cfg, m, split) for m in LLM_MODES}
    data = []
    for source, target, rows, y, scores in cells(cfg, split):
        esc = escalation_mask(scores["detector"], tau)
        llm = {}
        for m in LLM_MODES:
            p = np.array([look[m].get((target, int(r)), np.nan) for r in rows])
            if np.isnan(p[esc]).any():
                raise ValueError(f"missing {m} scores for escalated rows of {source} -> {target}")
            llm[m] = np.nan_to_num(p, nan=0.5)
        keep = calibration_keep(cfg, source, target, rows) if split == "dev" else np.ones(len(rows), bool)
        data.append({"source": source, "target": target, "rows": rows, "y": y, "scores": scores,
                     "det": scores["detector"], "esc": esc, "llm": llm, "keep": keep})
    return data


def calibration_rows(d: dict, use: np.ndarray, exclude_known: bool = True):
    """Rows of ``use`` that enter a calibration fit, with their weights (see stacking.py)."""
    if not exclude_known:
        return use, np.ones(int(use.sum()))
    return class_restoring_weights(d["y"], use, d["keep"])


def stacker_parts(data: List[dict], mode: str, exclude_known: bool = True):
    """(p_det, p_llm, y, weight) of the escalated development URLs of every transfer."""
    parts = []
    for d in data:
        rows, w = calibration_rows(d, d["esc"], exclude_known)
        parts.append((d["det"][rows], d["llm"][mode][rows], d["y"][rows], w))
    return parts


def fit_stackers(dev: List[dict], C: float, clip: float, exclude_known: bool = True) -> dict:
    """Final stacker per language model mode, fitted on all development transfers."""
    return {m: fit_stacker(stacker_parts(dev, m, exclude_known), C, clip) for m in LLM_MODES}
