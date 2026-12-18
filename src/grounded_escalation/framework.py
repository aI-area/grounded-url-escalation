"""End-to-end scoring of arbitrary URLs with trained components.

Used by ``scripts/predict.py`` and by the robustness and latency analyses. The
models of one training source are loaded; the final probability follows the
same steps as the batch pipeline: three readouts, uncertainty gate, evidence
retrieval in the pre-trained space, language model judgement and stacking.
"""
from __future__ import annotations

import json
from typing import Dict, Sequence

import numpy as np

from .config import Config
from .data import clean_url
from .detector import escalation_mask
from .knowledge import LanguageModelJudge, format_evidence
from .memory import CorpusIndex
from .readouts import FinetunedReadout, TreeReadout
from .stacking import combine


class Detector:
    """Stage II detector for one training source."""

    def __init__(self, cfg: Config, source: str):
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.seeds = cfg["encoder"]["seeds"]
        self.encoders = {}
        for k in self.seeds:
            m = SentenceTransformer(cfg.encoder_path(f"seed{k}"), device="cuda")
            m.max_seq_length = cfg["encoder"]["max_seq_length"]
            self.encoders[k] = m
        self.finetuned = {k: FinetunedReadout(cfg, k, source) for k in self.seeds}
        self.trees = {k: TreeReadout(cfg, k, source) for k in self.seeds}
        self.memory = CorpusIndex(cfg, "adapted")

    def readouts(self, urls: Sequence[str]) -> Dict[str, np.ndarray]:
        cleaned = [clean_url(u) for u in urls]
        emb = {k: m.encode(cleaned, batch_size=512, convert_to_numpy=True, normalize_embeddings=True,
                           show_progress_bar=False) for k, m in self.encoders.items()}
        p = self.cfg["memory"]
        out = {
            "finetune": np.mean([self.finetuned[k].predict(cleaned) for k in self.seeds], 0),
            "trees": np.mean([self.trees[k].predict(emb[k]) for k in self.seeds], 0),
            "memory": self.memory.vote(emb[p["encoder_seed"]].astype("float32"), p["k"], p["temperature"],
                                       p["exclude_similarity"]),
        }
        out["detector"] = (out["finetune"] + out["trees"] + out["memory"]) / 3
        return out


class Retriever:
    """Labelled evidence from the corpus, retrieved in the pre-trained space."""

    def __init__(self, cfg: Config):
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.encoder = SentenceTransformer(cfg.encoder_path("pretrained"), device="cuda")
        self.encoder.max_seq_length = cfg["encoder"]["max_seq_length"]
        self.index = CorpusIndex(cfg, "pretrained")

    def evidence(self, urls: Sequence[str]) -> list:
        r = self.cfg["retrieval"]
        q = self.encoder.encode([clean_url(u) for u in urls], batch_size=512, convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
        I, S = self.index.search(q, r["candidates"], r["exclude_similarity"])
        corpus_urls, labels = self.index.urls, self.index.labels
        return [format_evidence(u, i, s, corpus_urls, labels, r["shown"], r["max_example_chars"])
                for u, i, s in zip(urls, I, S)]


def load_stacker(cfg: Config):
    """Rebuild the final stacker from its saved coefficients."""
    from sklearn.linear_model import LogisticRegression

    coef = json.loads((cfg.results_dir() / "stacker.json").read_text())
    m = LogisticRegression()
    m.classes_ = np.array([0, 1])
    m.coef_ = np.array([[coef["a_detector"], coef["b_llm"]]])
    m.intercept_ = np.array([coef["c_intercept"]])
    return m


def _release_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Framework:
    """Detector, gate, retrieval, language model and stacker for one source.

    The stages are loaded one after another and released before the next one,
    so the corpus indexes and the language model never occupy the GPU together.
    """

    def __init__(self, cfg: Config, source: str):
        self.cfg = cfg
        self.source = source
        self.stacker = load_stacker(cfg)

    def score(self, urls: Sequence[str]) -> Dict[str, np.ndarray]:
        urls = [str(u) for u in urls]
        detector = Detector(self.cfg, self.source)
        r = detector.readouts(urls)
        del detector
        _release_gpu()
        p_det = r["detector"]
        escalated = escalation_mask(p_det, self.cfg["gate"]["tau"])
        p_llm = np.full(len(urls), 0.5)
        if escalated.any():
            selected = [urls[i] for i in np.flatnonzero(escalated)]
            retriever = Retriever(self.cfg)
            evidence = retriever.evidence(selected)
            del retriever
            _release_gpu()
            p_llm[escalated] = LanguageModelJudge(self.cfg["llm"]).score(selected, evidence)["probability"]
        final = combine(p_det, p_llm, escalated, self.stacker, self.cfg["stacking"]["clip"])
        return {**r, "escalated": escalated, "llm": p_llm, "final": final}


def load_stackers(cfg: Config) -> dict:
    """Final stackers of both language model inputs (``grounded``, ``url_only``)."""
    from sklearn.linear_model import LogisticRegression

    out = {}
    for mode, coef in json.loads((cfg.results_dir() / "summary.json").read_text())["stackers"].items():
        m = LogisticRegression()
        m.classes_ = np.array([0, 1])
        m.coef_ = np.array([[coef["a_detector"], coef["b_llm"]]])
        m.intercept_ = np.array([coef["c_intercept"]])
        out[mode] = m
    return out


def score_sources(cfg: Config, urls: Sequence[str], sources: Sequence[str] | None = None,
                  modes: Sequence[str] = ("grounded",)) -> Dict[str, np.ndarray]:
    """Score URLs with the framework of every training source in batch.

    The detectors run one source at a time; evidence and the language model are
    computed once per distinct URL escalated for at least one source. Returns
    ``detector_<source>``, ``llm_<mode>`` and ``<mode>_<source>`` (final
    probabilities) arrays aligned with ``urls``.
    """
    urls = [str(u) for u in urls]
    sources = list(sources or cfg.sources)
    tau, clip = cfg["gate"]["tau"], cfg["stacking"]["clip"]
    out: Dict[str, np.ndarray] = {}
    escalated_any = np.zeros(len(urls), bool)
    for source in sources:
        detector = Detector(cfg, source)
        out[f"detector_{source}"] = detector.readouts(urls)["detector"]
        del detector
        _release_gpu()
        escalated_any |= escalation_mask(out[f"detector_{source}"], tau)
    unique = sorted({u for u, e in zip(urls, escalated_any) if e})
    evidence = None
    if unique and "grounded" in modes:
        retriever = Retriever(cfg)
        evidence = retriever.evidence(unique)
        del retriever
        _release_gpu()
    judge = LanguageModelJudge(cfg["llm"]) if unique else None
    stackers = load_stackers(cfg)
    for mode in modes:
        p = judge.score(unique, evidence if mode == "grounded" else None)["probability"] if unique else []
        lookup = dict(zip(unique, p))
        out[f"llm_{mode}"] = np.array([lookup.get(u, 0.5) for u in urls])
        for source in sources:
            det = out[f"detector_{source}"]
            out[f"{mode}_{source}"] = combine(det, out[f"llm_{mode}"], escalation_mask(det, tau), stackers[mode], clip)
    del judge
    _release_gpu()
    return out


__all__ = ["Detector", "Retriever", "Framework", "load_stacker", "load_stackers", "score_sources", "release_gpu"]
release_gpu = _release_gpu
