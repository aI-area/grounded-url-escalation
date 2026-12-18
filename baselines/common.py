"""Shared data access for the equal-data baselines.

Both arms of every baseline see exactly the same rows as the proposed
framework:

* ``source_only``: the authors' recipe on the training and validation rows of
  one training source, starting from the authors' initial weights;
* ``equal_data``: Stage A trains the baseline's own classifier on the corpus
  training split (the data available to the proposed framework), then Stage B
  applies the authors' recipe on the source as above.

Each run writes positive-class probabilities for the held-out test split of the
source and for every row of the five external test sets.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grounded_escalation.config import Config, load_config, write_json  # noqa: E402
from grounded_escalation.data import load_dataset, prepare_corpus, source_split  # noqa: E402

ARMS = ("source_only", "equal_data")


def config(path: str) -> Config:
    return load_config(path)


def third_party(cfg: Config) -> Path:
    return Path(cfg["baselines"]["third_party"])


def output_dir(cfg: Config, model: str) -> Path:
    d = cfg.work_dir / "baselines" / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_a_budget(cfg: Config, model: str) -> Tuple[int | None, float]:
    """(epochs, seconds) for Stage A; ``None`` epochs means until the time cap."""
    s = cfg["baselines"]["stage_a"][model]
    seconds = float("inf") if s["hours"] is None else 3600.0 * s["hours"]
    return s["epochs"], seconds


def stage_b_seconds(cfg: Config) -> float:
    return 3600.0 * cfg["baselines"]["stage_b_hours"]


def load_module(name: str, path: Path):
    """Import a file from a baseline implementation under a unique module name
    (several implementations share file names)."""
    directory = str(Path(path).parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def corpus(cfg: Config, smoke: bool = False):
    """Stage A data: the corpus training split, shuffled with the baseline seed."""
    df, split = prepare_corpus(cfg)
    rows = split["train"]
    seed = cfg["baselines"]["seed"]
    if smoke:
        rows = np.random.RandomState(seed).choice(rows, min(4000, len(rows)), replace=False)
    order = np.random.RandomState(seed).permutation(rows)
    return df.url.to_numpy()[order].astype(str), df.phishing.to_numpy()[order].astype(int), order


def corpus_validation(cfg: Config, smoke: bool = False):
    df, split = prepare_corpus(cfg)
    rows = split["validation"][:2000] if smoke else split["validation"]
    return df.url.to_numpy()[rows].astype(str), df.phishing.to_numpy()[rows].astype(int)


def source(cfg: Config, name: str, smoke: bool = False):
    """Training and validation rows of a source; the authors' code splits them internally."""
    df = load_dataset(cfg, name)
    sp = source_split(cfg, name)
    rows = np.sort(np.r_[sp["train"], sp["validation"]])
    if smoke:
        rows = np.sort(np.random.RandomState(0).choice(rows, min(3000, len(rows)), replace=False))
    return df.url.to_numpy()[rows].astype(str), df.phishing.to_numpy()[rows].astype(int), rows


def evaluation_sets(cfg: Config, name: str, smoke: bool = False) -> Iterator[Tuple[str, pd.DataFrame, np.ndarray]]:
    """(set name, data frame, row positions) for the held-out test split of every
    training source (``<source>_test``; those of the other sources hold the
    development rows used for calibration), every external test set and every
    held-out test set."""
    sets = [(f"{s}_test", load_dataset(cfg, s), np.sort(source_split(cfg, s)["test"])) for s in cfg.sources]
    sets += [(t, load_dataset(cfg, t), None) for t in cfg.targets + cfg.held_out]
    for set_name, frame, rows in sets:
        if rows is None:
            rows = np.arange(len(frame))
        yield set_name, frame, (rows[:2000] if smoke else rows)


def save_scores(out: Path, set_name: str, frame: pd.DataFrame, rows: np.ndarray, probability) -> None:
    p = np.asarray(probability, dtype="float64").reshape(-1)
    if len(p) != len(rows) or not np.isfinite(p).all():
        raise ValueError(f"invalid scores for {set_name}")
    np.savez_compressed(Path(out) / f"{set_name}.npz", row_id=frame.row_id.to_numpy()[rows],
                        label=frame.phishing.to_numpy()[rows].astype("int8"), probability=p)


__all__ = ["ARMS", "config", "third_party", "output_dir", "stage_a_budget", "stage_b_seconds", "load_module",
           "corpus", "corpus_validation", "source", "evaluation_sets", "save_scores", "write_json",
           "load_dataset"]
