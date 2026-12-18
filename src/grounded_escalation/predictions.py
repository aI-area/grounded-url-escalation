"""Scores of other systems (baselines, simple references) aligned to dataset rows.

A system is described by a path template with the placeholders ``{source}``
(training source), ``{target}`` (scored dataset) and ``{set}``. For test
transfers ``{set}`` is the test set itself; for development transfers it is
``<target>_test``, the held-out test split of the target source, which is how
``baselines/`` names those files. Example::

    outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz

Each file holds the dataset row positions (``row_id`` or ``index``) and the
positive-class probabilities (``probability``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def score_path(template: str, split: str, source: str, target: str) -> Path:
    s = f"{target}_test" if split == "dev" else target
    return Path(template.format(source=source, target=target, set=s))


def load_scores(template: str, split: str, source: str, target: str, rows: np.ndarray,
                missing: float | None = None) -> np.ndarray:
    """Probabilities for ``rows`` of ``target``. Rows absent from the file raise an
    error unless ``missing`` is given (then they receive that value, e.g. NaN)."""
    z = np.load(score_path(template, split, source, target))
    ids = z["row_id"] if "row_id" in z else z["index"]
    pos = {int(r): i for i, r in enumerate(ids)}
    p = z["probability"].astype("float64")
    if missing is None:
        absent = [int(r) for r in rows if int(r) not in pos]
        if absent:
            raise KeyError(f"{len(absent)} rows of {target} missing from {score_path(template, split, source, target)}")
        return p[[pos[int(r)] for r in rows]]
    return np.array([p[pos[int(r)]] if int(r) in pos else missing for r in rows])


def parse_systems(items) -> dict:
    """``NAME=TEMPLATE`` arguments as a dictionary."""
    out = {}
    for item in items or []:
        name, template = item.split("=", 1)
        out[name] = template
    return out
