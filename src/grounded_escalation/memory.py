"""Labelled corpus memory: nearest-neighbour search over the corpus training split.

The same machinery serves two purposes:

* readout 3 of Stage II, a similarity-weighted label vote in the **adapted**
  encoder space;
* evidence retrieval for Stage III, in the **pre-trained** encoder space.

Stage I adaptation concentrates each class in a narrow region of the space
(analysis/similarity_by_epoch.py measures this), so near neighbours in the
adapted space are near-duplicates of one label rather than URLs that resemble
the query; that is why evidence is retrieved in the pre-trained space.
"""
from __future__ import annotations

import time
from typing import Tuple

import numpy as np

from .config import Config, write_json
from .data import clean_url, load_dataset, prepare_corpus, source_split
from .encoder import encode
from .utils import get_logger

log = get_logger(__name__)


def build_memory(cfg: Config, space: str) -> None:
    """Embed every corpus training URL in the ``adapted`` or ``pretrained`` space (fp16)."""
    out = cfg.memory_dir(space)
    if (out / "complete.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    corpus, split = prepare_corpus(cfg)
    train = np.sort(split["train"])
    urls = corpus.url.to_numpy()[train]
    labels = corpus.phishing.to_numpy()[train].astype("int8")
    encoder = cfg.encoder_path("pretrained" if space == "pretrained" else f"seed{cfg['memory']['encoder_seed']}")
    started = time.monotonic()
    emb = np.lib.format.open_memmap(out / "embeddings.npy", mode="w+", dtype="float16", shape=(len(urls), 384))
    step = 100_000
    for s in range(0, len(urls), step):
        emb[s:s + step] = encode(encoder, [clean_url(u) for u in urls[s:s + step]],
                                 max_seq_length=cfg["encoder"]["max_seq_length"], batch_size=1024, dtype="float16")
        log.info("%s memory: %d / %d", space, min(s + step, len(urls)), len(urls))
    emb.flush()
    np.save(out / "labels.npy", labels)
    np.save(out / "corpus_index.npy", train)
    write_json(out / "complete.json", {"space": space, "encoder": encoder, "rows": int(len(urls)),
                                       "phishing_share": float(labels.mean()), "seconds": time.monotonic() - started})


class CorpusIndex:
    """Exact cosine top-k search on the GPU over a fp16 corpus matrix."""

    def __init__(self, cfg: Config, space: str, device: str = "cuda"):
        import torch

        d = cfg.memory_dir(space)
        self.torch = torch
        self.device = device
        self.C = torch.tensor(np.load(d / "embeddings.npy"), device=device)
        self.labels = np.load(d / "labels.npy")
        self.corpus_index = np.load(d / "corpus_index.npy")
        self._urls = None
        self._cfg = cfg

    @property
    def urls(self) -> np.ndarray:
        """Corpus URLs aligned with the rows of the memory (loaded on first use)."""
        if self._urls is None:
            corpus, _ = prepare_corpus(self._cfg)
            self._urls = corpus.url.to_numpy()[self.corpus_index]
        return self._urls

    def search(self, queries: np.ndarray, k: int, exclude: float, batch: int = 2048,
               chunk: int = 1_000_000) -> Tuple[np.ndarray, np.ndarray]:
        """Top-``k`` corpus rows by cosine similarity, skipping near-identical
        entries (similarity >= ``exclude``) so a URL is never matched to its own copy."""
        torch = self.torch
        n = len(queries)
        I = np.empty((n, k), dtype=np.int64)
        S = np.empty((n, k), dtype=np.float32)
        for s in range(0, n, batch):
            q = torch.tensor(np.asarray(queries[s:s + batch], dtype="float32"), device=self.device)
            q = (q / q.norm(dim=1, keepdim=True).clamp(min=1e-9)).half()
            best_v = best_i = None
            for c0 in range(0, self.C.shape[0], chunk):
                sim = (q @ self.C[c0:c0 + chunk].T).float()
                sim[sim >= exclude] = -2.0
                v, i = sim.topk(k, dim=1)
                i = i + c0
                if best_v is None:
                    best_v, best_i = v, i
                else:
                    vv, ii = torch.cat([best_v, v], 1), torch.cat([best_i, i], 1)
                    top = vv.topk(k, dim=1)
                    best_v, best_i = top.values, torch.gather(ii, 1, top.indices)
            I[s:s + batch] = best_i.cpu().numpy()
            S[s:s + batch] = best_v.cpu().numpy()
        return I, S

    def vote(self, queries: np.ndarray, k: int, temperature: float, exclude: float) -> np.ndarray:
        """Readout 3: similarity-weighted average label of the k nearest corpus URLs,
        with weights exp((s - 1) / temperature)."""
        I, S = self.search(queries, k, exclude)
        w = np.exp((S.astype("float64") - 1.0) / temperature)
        return (w * self.labels[I]).sum(1) / w.sum(1)


def score_memory(cfg: Config) -> None:
    """Readout-3 scores for every dataset: the held-out test split of each source
    (which contains all development rows) and every row of each test set."""
    p = cfg["memory"]
    index = CorpusIndex(cfg, "adapted")
    encoder = f"seed{p['encoder_seed']}"
    for name in cfg.sources + cfg.targets:
        path = cfg.memory_score_file(name)
        if path.exists():
            continue
        E = np.load(cfg.embedding_file(encoder, name), mmap_mode="r")
        rows = source_split(cfg, name)["test"] if name in cfg.sources else np.arange(len(load_dataset(cfg, name)))
        score = index.vote(np.asarray(E[rows], dtype="float32"), p["k"], p["temperature"], p["exclude_similarity"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, index=rows, score=score)
        log.info("memory scores for %s: %d rows", name, len(rows))


def memory_lookup(cfg: Config, name: str, rows: np.ndarray) -> np.ndarray:
    z = np.load(cfg.memory_score_file(name))
    pos = {int(r): i for i, r in enumerate(z["index"])}
    return z["score"][[pos[int(r)] for r in rows]].astype("float64")
