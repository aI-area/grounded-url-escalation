"""The Stage II detector score and the uncertainty gate.

The detector probability is the unweighted mean of the three readouts, where
readouts 1 and 2 are themselves averaged over the three Stage I seeds:

    p_det = ( mean_k p_finetune_k + mean_k p_trees_k + p_memory ) / 3
"""
from __future__ import annotations

from typing import Dict, Iterator, Tuple

import numpy as np

from .config import Config
from .memory import memory_lookup
from .utils import load_predictions


def escalation_mask(p_det: np.ndarray, tau: float) -> np.ndarray:
    """URLs whose detector probability lies within ``tau`` of 0.5 are escalated."""
    return np.abs(np.asarray(p_det) - 0.5) < tau


def detector_cell(cfg: Config, split: str, source: str, target: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Row positions, labels and per-readout probabilities for one cell."""
    seeds = cfg["encoder"]["seeds"]
    ref_rows = ref_y = None
    parts: Dict[str, list] = {"finetune": [], "trees": []}
    for readout in parts:
        for k in seeds:
            rows, y, p = load_predictions(cfg.prediction_file(readout, f"seed{k}", split, source, target))
            if ref_rows is None:
                ref_rows, ref_y = rows, y
            elif not (np.array_equal(rows, ref_rows) and np.array_equal(y, ref_y)):
                raise ValueError(f"misaligned predictions: {readout} seed {k} {split} {source} {target}")
            parts[readout].append(p)
    scores = {
        "finetune": np.mean(parts["finetune"], 0),
        "trees": np.mean(parts["trees"], 0),
        "memory": memory_lookup(cfg, target, ref_rows),
    }
    scores["detector"] = (scores["finetune"] + scores["trees"] + scores["memory"]) / 3
    return ref_rows, ref_y, scores


def cells(cfg: Config, split: str) -> Iterator[Tuple[str, str, np.ndarray, np.ndarray, Dict[str, np.ndarray]]]:
    """Yield (source, target, rows, labels, scores) for every development pair or test transfer."""
    it = cfg.pairs if split == "dev" else list(cfg.transfers())
    for source, target in it:
        rows, y, scores = detector_cell(cfg, split, source, target)
        yield source, target, rows, y, scores
