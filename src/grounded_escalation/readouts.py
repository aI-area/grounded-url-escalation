"""Stage II: three readouts of the adapted representation.

1. ``finetune``: the adapted encoder fine-tuned end to end with a linear head.
2. ``trees``: gradient-boosted trees on the frozen adapted embedding.
3. ``memory``: a similarity-weighted label vote over the labelled corpus in the
   adapted space (implemented in :mod:`grounded_escalation.memory`).

Readouts 1 and 2 are trained once per training source and per Stage I seed.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .config import Config, write_json
from .data import clean_url, evaluation_rows, load_dataset, source_split
from .utils import get_logger, save_predictions

log = get_logger(__name__)


# ---------------------------------------------------------------------- readout 1
def _classifier(encoder_path: str, dropout: float):
    import torch.nn as nn
    from transformers import AutoModel

    class URLClassifier(nn.Module):
        """Mean-pooled token states, dropout and a two-way linear head."""

        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(encoder_path)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(self.encoder.config.hidden_size, 2)

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return self.head(self.dropout(pooled))

    return URLClassifier()


class FinetunedReadout:
    """Inference wrapper for a trained readout-1 model."""

    def __init__(self, cfg: Config, seed: int, source: str, device: str = "cuda"):
        import torch
        from transformers import AutoTokenizer

        p = cfg["finetune"]
        encoder_path = cfg.encoder_path(f"seed{seed}")
        self.torch = torch
        self.device = device
        self.max_length = p["max_length"]
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_path)
        self.net = _classifier(encoder_path, p["dropout"]).to(device)
        state = torch.load(cfg.model_dir("finetune", seed, source) / "best.pt", map_location=device)
        self.net.load_state_dict(state)
        self.net.eval()

    def predict(self, cleaned_urls, batch_size: int = 1024) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            for s in range(0, len(cleaned_urls), batch_size):
                t = self.tokenizer(list(cleaned_urls[s:s + batch_size]), padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors="pt").to(self.device)
                logits = self.net(t["input_ids"], t["attention_mask"]).float()
                out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(out).astype("float64") if out else np.empty(0)


def train_finetune(cfg: Config, seed: int, source: str) -> None:
    """Fine-tune the seed-``seed`` encoder on one training source, keep the
    checkpoint with the lowest validation log-loss and score every development
    and test cell of that source."""
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    out = cfg.model_dir("finetune", seed, source)
    if (out / "complete.json").exists():
        log.info("finetune seed %d %s already trained", seed, source)
        return
    out.mkdir(parents=True, exist_ok=True)
    p = cfg["finetune"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    encoder_path = cfg.encoder_path(f"seed{seed}")
    tokenizer = AutoTokenizer.from_pretrained(encoder_path)
    net = _classifier(encoder_path, p["dropout"]).to(device)

    df = load_dataset(cfg, source)
    split = source_split(cfg, source)
    y = df.phishing.to_numpy().astype(int)
    urls = df.url.map(clean_url).to_numpy()
    tr, va = split["train"], split["validation"]

    def batch(u):
        t = tokenizer(list(u), padding=True, truncation=True, max_length=p["max_length"], return_tensors="pt")
        return t["input_ids"].to(device), t["attention_mask"].to(device)

    def predict(u, bs=1024):
        net.eval()
        probs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for s in range(0, len(u), bs):
                ids, mask = batch(u[s:s + bs])
                probs.append(torch.softmax(net(ids, mask).float(), -1)[:, 1].cpu().numpy())
        net.train()
        return np.concatenate(probs).astype("float64")

    bs = p["batch_size"]
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * p["epochs"]
    optimizer = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": p["encoder_lr"]},
                                   {"params": net.head.parameters(), "lr": p["head_lr"]}], weight_decay=p["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(p["warmup_ratio"] * total), total)
    scaler = torch.cuda.amp.GradScaler()
    criterion = nn.CrossEntropyLoss()
    eval_every = max(1, steps_per_epoch // p["evaluations_per_epoch"])
    best, bad, step, history = np.inf, 0, 0, []
    rng = np.random.RandomState(seed)
    started = time.monotonic()
    stop = False
    for epoch in range(p["epochs"]):
        perm = rng.permutation(tr)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            ids, mask = batch(urls[b])
            target = torch.tensor(y[b], device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(net(ids, mask).float(), target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), p["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if step % eval_every == 0 or step == total:
                pv = np.clip(predict(urls[va]), 1e-7, 1 - 1e-7)
                val_loss = float(-np.mean(y[va] * np.log(pv) + (1 - y[va]) * np.log(1 - pv)))
                history.append({"step": step, "epoch": epoch, "val_logloss": val_loss, "seconds": time.monotonic() - started})
                log.info("seed %d %s step %d val log-loss %.5f", seed, source, step, val_loss)
                if val_loss < best - 1e-5:
                    best, bad = val_loss, 0
                    torch.save(net.state_dict(), out / "best.pt")
                else:
                    bad += 1
                    if bad >= p["patience"]:
                        stop = True
                        break
        if stop:
            break

    net.load_state_dict(torch.load(out / "best.pt", map_location=device))
    for split_name, targets in (("dev", [t for t in cfg.sources if t != source]), ("test", cfg.targets)):
        for target in targets:
            rows = evaluation_rows(cfg, split_name, source, target)
            dt = load_dataset(cfg, target)
            save_predictions(cfg.prediction_file("finetune", f"seed{seed}", split_name, source, target), rows,
                             dt.phishing.to_numpy()[rows], predict(dt.url.map(clean_url).to_numpy()[rows]))
    write_json(out / "complete.json", {"seed": seed, "source": source, "best_val_logloss": best, "steps": step,
                                       "history": history, "train_rows": int(len(tr)), "seconds": time.monotonic() - started})


# ---------------------------------------------------------------------- readout 2
TREE_ENCODERS = {
    "contrastive": ("trees", lambda seed: f"seed{seed}"),
    "supervised": ("trees_supervised", lambda seed: f"supervised{seed}"),
    "pretrained": ("trees_pretrained", lambda seed: "pretrained"),
}


class TreeReadout:
    """Inference wrapper for a trained readout-2 model (uses the early-stopping iteration)."""

    def __init__(self, cfg: Config, seed: int, source: str, readout: str = "trees"):
        import xgboost as xgb

        self.booster = xgb.Booster()
        self.booster.load_model(str(cfg.model_dir(readout, seed, source) / "model.json"))
        best = self.booster.attr("best_iteration")
        self.iteration_range = (0, int(best) + 1) if best is not None else (0, 0)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        return self.booster.predict(xgb.DMatrix(np.asarray(embeddings, dtype="float32")),
                                    iteration_range=self.iteration_range).astype("float64")


def train_trees(cfg: Config, seed: int, source: str, encoder_family: str = "contrastive") -> None:
    """Gradient-boosted trees on a frozen embedding of one source.

    ``encoder_family`` selects the embedding: the contrastively adapted encoder
    of seed ``seed`` (the proposed readout 2), or, for the Stage I ablation, the
    supervised encoder of that seed or the pre-trained encoder.
    """
    import xgboost as xgb

    readout, encoder_of = TREE_ENCODERS[encoder_family]
    encoder = encoder_of(seed)
    out = cfg.model_dir(readout, seed, source)
    if (out / "complete.json").exists():
        log.info("%s seed %d %s already trained", readout, seed, source)
        return
    out.mkdir(parents=True, exist_ok=True)
    p = cfg["trees"]
    started = time.monotonic()
    E = np.load(cfg.embedding_file(encoder, source), mmap_mode="r")
    y = load_dataset(cfg, source).phishing.to_numpy().astype(int)
    split = source_split(cfg, source)
    tr, va = split["train"], split["validation"]
    model = xgb.XGBClassifier(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
        subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], max_delta_step=p["max_delta_step"],
        tree_method="hist", device="cuda", n_jobs=-1, random_state=p["random_state"],
        early_stopping_rounds=p["early_stopping_rounds"], eval_metric="logloss")
    model.fit(np.asarray(E[tr]), y[tr], eval_set=[(np.asarray(E[va]), y[va])], verbose=False)
    model.save_model(out / "model.json")
    trained = TreeReadout(cfg, seed, source, readout)
    splits = (("dev", [t for t in cfg.sources if t != source]), ("test", cfg.targets))
    if encoder_family != "contrastive":
        splits = (("test", cfg.targets),)  # the ablation is reported on the test transfers only
    for split_name, targets in splits:
        for target in targets:
            rows = evaluation_rows(cfg, split_name, source, target)
            Et = np.load(cfg.embedding_file(encoder, target), mmap_mode="r")
            save_predictions(cfg.prediction_file(readout, f"seed{seed}", split_name, source, target), rows,
                             load_dataset(cfg, target).phishing.to_numpy()[rows], trained.predict(np.asarray(Et[rows])))
    write_json(out / "complete.json", {"seed": seed, "source": source, "encoder": encoder,
                                       "best_iteration": int(model.best_iteration), "seconds": time.monotonic() - started})
