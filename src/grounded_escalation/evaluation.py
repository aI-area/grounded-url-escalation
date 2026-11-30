"""Shared evaluation logic: assemble detector and language model scores per
transfer and fit the stackers on the development transfers."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import Config
from .detector import cells, escalation_mask
from .stacking import fit_stacker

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
        data.append({"source": source, "target": target, "rows": rows, "y": y, "scores": scores,
                     "det": scores["detector"], "esc": esc, "llm": llm})
    return data


def stacker_parts(data: List[dict], mode: str):
    return [(d["det"][d["esc"]], d["llm"][mode][d["esc"]], d["y"][d["esc"]]) for d in data]


def fit_stackers(dev: List[dict], C: float, clip: float) -> dict:
    """Final stacker per language model mode, fitted on all development transfers."""
    return {m: fit_stacker(stacker_parts(dev, m), C, clip) for m in LLM_MODES}
