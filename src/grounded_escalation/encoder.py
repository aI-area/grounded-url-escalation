"""Stage I: pairwise adaptation of a sentence encoder to URLs (supervised
similarity learning; called ``contrastive`` in the code and file names).

Each training example pairs an anchor URL with a partner of the same class
(target cosine 1) or of the other class (target cosine 0), with probability
1/2 each, so same-class and cross-class pairs are balanced in expectation. The
cosine-regression objective pulls same-class URLs together and pushes the two
classes towards orthogonal directions.

For the Stage I ablation the same encoder can instead be trained with a
classification objective (``objective="supervised"``): a linear head on the
sentence embedding with binary cross-entropy, on the same URLs, with the same
schedule and the same number of optimiser updates.
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import List, Sequence

import numpy as np

from .config import Config, write_json
from .data import prepare_corpus
from .utils import get_logger, set_seed

log = get_logger(__name__)


class RandomPairDataset:
    """Anchors cover every training URL once per epoch; partners are drawn at random."""

    def __init__(self, phishing: Sequence[str], legitimate: Sequence[str]):
        self.phishing = list(phishing)
        self.legitimate = list(legitimate)

    def __len__(self) -> int:
        return len(self.phishing) + len(self.legitimate)

    def __getitem__(self, idx: int):
        from sentence_transformers import InputExample

        if idx < len(self.phishing):
            anchor, same, other = self.phishing[idx], self.phishing, self.legitimate
        else:
            anchor, same, other = self.legitimate[idx - len(self.phishing)], self.legitimate, self.phishing
        if random.random() < 0.5:
            return InputExample(texts=[anchor, random.choice(same)], label=1.0)
        return InputExample(texts=[anchor, random.choice(other)], label=0.0)


class LabelledURLDataset:
    """One example per URL, for the classification objective."""

    def __init__(self, urls: Sequence[str], labels: Sequence[int]):
        self.urls, self.labels = list(urls), list(labels)

    def __len__(self) -> int:
        return len(self.urls)

    def __getitem__(self, idx: int):
        from sentence_transformers import InputExample

        return InputExample(texts=[self.urls[idx]], label=float(self.labels[idx]))


def _classification_loss(model):
    import torch

    class BinaryClassificationLoss(torch.nn.Module):
        """Linear head on the sentence embedding with binary cross-entropy."""

        def __init__(self):
            super().__init__()
            self.model = model
            self.head = torch.nn.Linear(model.get_sentence_embedding_dimension(), 1)

        def forward(self, features, labels):
            emb = self.model(features[0])["sentence_embedding"]
            return torch.nn.functional.binary_cross_entropy_with_logits(self.head(emb).squeeze(-1), labels.float())

    return BinaryClassificationLoss()


def _checkpoint_saver(out, epoch: int, per_epoch: int):
    """Evaluator that only saves the encoder ``per_epoch - 1`` times within an epoch
    (the end of the epoch is saved separately) as ``e<epoch-1>.<25|50|75>``."""
    from sentence_transformers.evaluation import SentenceEvaluator

    class Saver(SentenceEvaluator):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.primary_metric = None

        def __call__(self, model, output_path=None, epoch_=-1, steps=-1):
            self.calls += 1
            if self.calls < per_epoch:
                model.save(str(out / f"e{epoch - 1}.{round(100 * self.calls / per_epoch)}"))
            return 0.0

    return Saver()


def train_encoder(cfg: Config, seed: int, objective: str = "contrastive", checkpoints_per_epoch: int = 0,
                  out=None) -> str:
    """Adapt the base encoder on the corpus training split and save the final (epoch-3) weights.

    With ``checkpoints_per_epoch = k > 0`` (used by analysis/similarity_by_epoch.py)
    the encoder is also saved k times per epoch below ``out``: ``e<i>.<pct>``
    within an epoch and ``e<i>.0`` after epoch i.
    """
    import torch
    from sentence_transformers import SentenceTransformer, losses
    from torch.utils.data import DataLoader

    if objective not in ("contrastive", "supervised"):
        raise ValueError(objective)
    out = cfg.encoder_dir(seed, objective) if out is None else Path(out)
    if (out / "complete.json").exists():
        log.info("%s encoder seed %d already trained", objective, seed)
        return str(out)
    p = cfg["encoder"]
    set_seed(seed)
    corpus, split = prepare_corpus(cfg)
    train = corpus.iloc[split["train"]]
    phishing: List[str] = train.loc[train.phishing == 1, "url"].tolist()
    legitimate: List[str] = train.loc[train.phishing == 0, "url"].tolist()
    log.info("%s training on %d phishing and %d legitimate URLs", objective, len(phishing), len(legitimate))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(p["base_model"], device=device)
    model.max_seq_length = p["max_seq_length"]
    loss = (losses.CosineSimilarityLoss(model) if objective == "contrastive" else _classification_loss(model)).to(device)
    started = time.monotonic()
    records = []
    for epoch in range(1, p["epochs"] + 1):
        t0 = time.monotonic()
        if objective == "contrastive":
            dataset = RandomPairDataset(phishing, legitimate)
        else:
            dataset = LabelledURLDataset(train.url.tolist(), train.phishing.tolist())
        loader = DataLoader(dataset, shuffle=True, batch_size=p["batch_size"],
                            num_workers=p["num_workers"], pin_memory=True)
        warmup = int(len(dataset) // p["batch_size"] * p["warmup_ratio"]) if epoch == 1 else 0
        extra = {}
        if checkpoints_per_epoch:
            extra = {"evaluator": _checkpoint_saver(out, epoch, checkpoints_per_epoch),
                     "evaluation_steps": len(loader) // checkpoints_per_epoch}
        model.fit(train_objectives=[(loader, loss)], epochs=1, warmup_steps=warmup,
                  optimizer_params={"lr": p["learning_rate"], "weight_decay": p["weight_decay"]},
                  show_progress_bar=True, use_amp=True, save_best_model=False, **extra)
        model.save(str(out / f"e{epoch}.0") if checkpoints_per_epoch else str(out))
        if objective == "supervised":
            torch.save(loss.head.state_dict(), out / "classification_head.pt")
        records.append({"epoch": epoch, "updates": len(loader), "seconds": time.monotonic() - t0})
        log.info("epoch %d done in %.0f s", epoch, records[-1]["seconds"])
        del dataset, loader
    write_json(out / "complete.json", {
        "seed": seed, "objective": objective, "base_model": p["base_model"], "epochs": p["epochs"], "batch_size": p["batch_size"],
        "learning_rate": p["learning_rate"], "weight_decay": p["weight_decay"],
        "training_urls": len(phishing) + len(legitimate), "epoch_records": records,
        "seconds": time.monotonic() - started,
    })
    return str(out)


def encode(model_path: str, urls: Sequence[str], max_seq_length: int = 256, batch_size: int = 512,
           chunk: int = 20000, dtype: str = "float32") -> np.ndarray:
    """L2-normalised sentence embeddings of already cleaned URLs."""
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = max_seq_length
    out = np.empty((len(urls), model.get_sentence_embedding_dimension()), dtype=dtype)
    for s in range(0, len(urls), chunk):
        out[s:s + chunk] = model.encode(list(urls[s:s + chunk]), batch_size=batch_size, show_progress_bar=False,
                                        convert_to_numpy=True, normalize_embeddings=True).astype(dtype)
    return out
