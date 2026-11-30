"""Small shared helpers: seeding, prediction files and logging."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
    return logging.getLogger(name)


def save_predictions(path: str | Path, index: np.ndarray, label: np.ndarray, probability: np.ndarray) -> None:
    """Save positive-class probabilities aligned to dataset row positions."""
    probability = np.asarray(probability, dtype="float64").reshape(-1)
    if len(probability) != len(index) or not np.isfinite(probability).all():
        raise ValueError(f"invalid predictions for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, index=np.asarray(index), label=np.asarray(label, dtype="int8"), probability=probability)


def load_predictions(path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (index, label, probability) sorted by row index."""
    z = np.load(path)
    order = np.argsort(z["index"])
    return z["index"][order], z["label"][order].astype(int), z["probability"][order].astype(float)
