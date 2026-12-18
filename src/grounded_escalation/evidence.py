"""Evidence retrieval for sets of dataset rows (Stage III and its analyses)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

from .config import Config
from .data import load_dataset
from .knowledge import Example, select_evidence
from .memory import CorpusIndex
from .utils import get_logger

log = get_logger(__name__)


def retrieve(cfg: Config, need: Dict[str, Iterable[int]], shown: int | None = None,
             index: CorpusIndex | None = None) -> Dict[Tuple[str, int], Tuple[str, List[Example], float]]:
    """For every (dataset, row) in ``need``: the URL, its first ``shown`` labelled
    corpus examples in the pre-trained space and the top-1 similarity."""
    r = cfg["retrieval"]
    shown = shown or r["shown"]
    index = index or CorpusIndex(cfg, "pretrained")
    corpus_urls, labels = index.urls, index.labels
    out = {}
    for name in sorted(need):
        rows = np.array(sorted({int(x) for x in need[name]}))
        if not len(rows):
            continue
        urls = load_dataset(cfg, name).url.astype(str).to_numpy()[rows]
        Q = np.load(cfg.embedding_file("pretrained", name), mmap_mode="r")
        I, S = index.search(np.asarray(Q[rows], dtype="float32"), max(r["candidates"], 2 * shown),
                            r["exclude_similarity"])
        for row, url, ii, ss in zip(rows, urls, I, S):
            out[(name, int(row))] = (url, select_evidence(url, ii, ss, corpus_urls, labels, shown,
                                                          r["max_example_chars"]), float(ss[0]))
        log.info("%s: evidence for %d URLs", name, len(rows))
    return out
