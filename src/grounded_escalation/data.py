"""Dataset loading, URL normalisation and leakage-aware splits.

Every dataset is a CSV file (optionally gzip-compressed) with a ``url`` column
and a binary ``phishing`` column (1 = phishing, 0 = legitimate). Loaded datasets are cached as pickled
data frames with a stable ``row_id`` (the row position in the CSV) and the
registered domain of each URL.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import Config, write_json

MAX_URL_CHARS = 512


# ---------------------------------------------------------------------- URLs
def clean_url(url: str) -> str:
    """Normalisation applied before every encoder: repair mojibake, strip,
    lower-case, add an explicit scheme when missing and truncate."""
    import ftfy

    u = ftfy.fix_text(str(url)).strip().lower()
    if u and not u.startswith(("http://", "https://")):
        u = "http://" + u
    return u[:MAX_URL_CHARS]


@lru_cache(maxsize=1)
def _extractor():
    import tldextract

    # Bundled public-suffix snapshot only; never fetches the list over the network.
    return tldextract.TLDExtract(suffix_list_urls=())


def registered_domain(url: str) -> str:
    ext = _extractor()(str(url))
    return ext.registered_domain or "unknown"


def match_key(url: str) -> str:
    """Scheme-, ``www.``- and trailing-slash-insensitive form of a URL, used to keep
    a URL from being shown as evidence for itself and to find URLs shared
    between datasets."""
    import re

    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", str(url).strip().lower())
    return (u[4:] if u.startswith("www.") else u).rstrip("/")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------- datasets
def load_dataset(cfg: Config, name: str) -> pd.DataFrame:
    """Load a source or target dataset (cached after the first call)."""
    directory = cfg.dataset_dir(name)
    cache = directory / "rows.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    path = cfg.dataset_file(name)
    df = pd.read_csv(path, encoding=cfg["datasets"]["encoding"], usecols=["url", "phishing"],
                     keep_default_na=False, dtype={"url": str})
    if (df.url == "").any() or df.phishing.isna().any():
        raise ValueError(f"{name}: missing url or label values")
    df["url"] = df.url.astype(str)
    df["phishing"] = df.phishing.astype(int)
    if not df.phishing.isin([0, 1]).all():
        raise ValueError(f"{name}: labels must be 0 or 1")
    df["row_id"] = np.arange(len(df))
    df["domain"] = [registered_domain(u) for u in df.url]
    directory.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    write_json(directory / "manifest.json", {
        "dataset": name, "file": path.name, "sha256": sha256(path), "rows": len(df),
        "phishing": int(df.phishing.sum()), "legitimate": int((df.phishing == 0).sum()),
    })
    return df


def source_split(cfg: Config, name: str) -> Dict[str, np.ndarray]:
    """Domain-disjoint 80/10/10 split of a training source.

    Registered domains never cross partitions, so the validation and test rows
    cannot be solved by memorising a domain seen in training.
    """
    path = cfg.dataset_dir(name) / "split.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in ("train", "validation", "test")}
    df = load_dataset(cfg, name)
    seed = cfg["datasets"]["split_seed"]
    train, temp = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                       .split(df, df.phishing, df.domain))
    val_rel, test_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
                             .split(temp, df.phishing.iloc[temp], df.domain.iloc[temp]))
    val, test = temp[val_rel], temp[test_rel]
    dom = df.domain.to_numpy()
    assert not set(dom[train]) & set(dom[val])
    assert not set(dom[train]) & set(dom[test])
    assert not set(dom[val]) & set(dom[test])
    np.savez_compressed(path, train=train, validation=val, test=test)
    return {"train": train, "validation": val, "test": test}


# ---------------------------------------------------------------------- corpus
def prepare_corpus(cfg: Config) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Clean the labelled corpus and hold out a registered-domain-disjoint
    validation split (used for early stopping only)."""
    out = cfg.corpus_dir
    if (out / "cleaned.pkl").exists() and (out / "split.npz").exists():
        z = np.load(out / "split.npz")
        return pd.read_pickle(out / "cleaned.pkl"), {"train": z["train"], "validation": z["validation"]}
    df = pd.read_csv(cfg.corpus_file, usecols=["url", "phishing"], low_memory=False)
    df["phishing"] = pd.to_numeric(df.phishing, errors="coerce")
    df = df.dropna(subset=["phishing", "url"])
    df["phishing"] = df.phishing.astype(int)
    if not df.phishing.isin([0, 1]).all():
        raise ValueError("corpus labels must be 0 or 1")
    df["url"] = df.url.astype(str).str.strip().str.lower()
    no_scheme = ~df.url.str.startswith(("http://", "https://"))
    df.loc[no_scheme, "url"] = "http://" + df.loc[no_scheme, "url"]
    df["url"] = df.url.str.slice(0, MAX_URL_CHARS)
    df = df[df.url.str.len() > 5].reset_index(drop=True)
    domains = np.array([registered_domain(u) for u in df.url], dtype=object)
    n_val = cfg["datasets"]["corpus_validation_domains"]
    seed = cfg["datasets"]["split_seed"]
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
                      .split(df, df.phishing, domains))
    assert not set(domains[train]) & set(domains[val])
    df["domain"] = domains
    out.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out / "cleaned.pkl")
    np.savez_compressed(out / "split.npz", train=train, validation=val)
    write_json(out / "manifest.json", {
        "file": cfg.corpus_file.name, "sha256": sha256(cfg.corpus_file), "rows": len(df),
        "train_rows": len(train), "validation_rows": len(val), "validation_domains": n_val,
    })
    return df, {"train": train, "validation": val}


def corpus_domains(cfg: Config) -> set:
    df, _ = prepare_corpus(cfg)
    return set(df.domain.astype(str)) - {"unknown", "nan", ""}


# ---------------------------------------------------------------------- development rows
def dev_rows(cfg: Config, source: str, target: str) -> np.ndarray:
    """Rows of the held-out test split of training source ``target`` used to
    evaluate a model trained on ``source``, with every URL that also occurs
    (after cleaning) in the training split of ``source`` removed."""
    path = cfg.dev_rows_file(source, target)
    if path.exists():
        return np.load(path)
    src, tgt = load_dataset(cfg, source), load_dataset(cfg, target)
    seen = set(src.url.map(clean_url).to_numpy()[source_split(cfg, source)["train"]])
    test = source_split(cfg, target)["test"]
    cleaned = tgt.url.map(clean_url).to_numpy()[test]
    keep = test[~pd.Series(cleaned).isin(seen).to_numpy()]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, keep)
    return keep


def evaluation_rows(cfg: Config, split: str, source: str, target: str) -> np.ndarray:
    """Row positions scored for one cell: development rows for ``split='dev'``,
    every row of the external test set for ``split='test'``."""
    if split == "dev":
        return dev_rows(cfg, source, target)
    return np.arange(len(load_dataset(cfg, target)))


# ---------------------------------------------------------------------- calibration rows
_KEYS: Dict[tuple, set] = {}


def _keys(cfg: Config, what: str) -> set:
    """Match keys of the corpus training split (``what='corpus'``) or of every row of a dataset."""
    key = (str(cfg.work_dir), what)
    if key not in _KEYS:
        if what == "corpus":
            corpus, split = prepare_corpus(cfg)
            urls = corpus.url.to_numpy()[split["train"]]
        elif what == "corpus_all":
            urls = prepare_corpus(cfg)[0].url.to_numpy()
        else:
            urls = load_dataset(cfg, what).url.astype(str).to_numpy()
        _KEYS[key] = set(map(match_key, urls))
    return _KEYS[key]


def calibration_keep(cfg: Config, source: str, target: str, rows: np.ndarray) -> np.ndarray:
    """True for the development rows that may enter a calibration fit.

    A development row is left out when its URL, ignoring the scheme, ``www.``
    and a final slash, occurs in the corpus training split or anywhere in the
    training source ``source``. Such URLs could have been seen by the detector
    or by the corpus memory, so they would make the detector look more reliable
    on development rows than on new URLs.
    """
    path = cfg.calibration_keep_file(source, target)
    if not path.exists():
        seen = _keys(cfg, "corpus") | _keys(cfg, source)
        all_rows = dev_rows(cfg, source, target)
        urls = load_dataset(cfg, target).url.astype(str).to_numpy()[all_rows]
        keep = np.array([match_key(u) not in seen for u in urls])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, rows=all_rows, keep=keep)
    z = np.load(path)
    lookup = dict(zip(z["rows"].tolist(), z["keep"].tolist()))
    return np.array([lookup[int(r)] for r in rows], dtype=bool)


def held_out_rows(cfg: Config, name: str) -> np.ndarray:
    """Primary rows of a held-out test set: one row per normalised URL, and no URL
    that occurs in the corpus, in a training source or in another test set."""
    seen = set(_keys(cfg, "corpus_all"))
    for other in cfg.sources + cfg.targets:
        seen |= _keys(cfg, other)
    keys = load_dataset(cfg, name).url.astype(str).map(match_key)
    return np.flatnonzero((~keys.isin(seen) & ~keys.duplicated()).to_numpy())
