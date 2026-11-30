"""A learned retrieval-attention readout (in the spirit of TabR) compared with the
fixed tree and memory readouts.

For a query embedding q and its 32 corpus neighbours (e_j, y_j, s_j) in the
adapted space, the head computes

    a_j   = softmax_j( -||W_k q - W_k e_j||^2 + w_s * s_j )
    v_j   = E[y_j] + T(W_k q - W_k e_j)
    p_hat = sigmoid( MLP( MLP(q) + sum_j a_j v_j ) )

with width 256. It is trained on each source (AdamW, learning rate 3e-4,
weight decay 1e-5, batch 1,024, at most 10 epochs, early stopping on the
validation log-loss with patience 2) for three seeds whose outputs are averaged.

Steps:
    python analysis/retrieval_attention_head.py neighbours
    python analysis/retrieval_attention_head.py train --source TR-1      # and TR-2, TR-3
    python analysis/retrieval_attention_head.py evaluate

Candidate detectors (no knowledge stage): the head alone, fine-tuned + head,
fine-tuned + trees + head, and the proposed three-readout detector. The
selection rule on the development transfers is the one used for Stage II: the
least expensive candidate within 0.10 AP points of the best.
"""
import argparse
import time

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import evaluation_rows, load_dataset, source_split
from grounded_escalation.detector import detector_cell
from grounded_escalation.memory import CorpusIndex
from grounded_escalation.metrics import binary_metrics
from grounded_escalation.utils import get_logger, load_predictions, save_predictions

log = get_logger("retrieval_head")
K = 32
SEEDS = (42, 43, 44)
COST_ORDER = ["Retrieval head only", "Fine-tuned + retrieval head", "Fine-tuned + boosted trees + memory vote",
              "Fine-tuned + boosted trees + retrieval head"]


def neighbour_file(cfg, name):
    return cfg.work_dir / "retrieval_head" / "neighbours" / f"{name}.npz"


def neighbours(cfg):
    p = cfg["memory"]
    index = CorpusIndex(cfg, "adapted")
    encoder = f"seed{p['encoder_seed']}"
    for name in cfg.sources + cfg.targets:
        f = neighbour_file(cfg, name)
        if f.exists():
            continue
        Q = np.load(cfg.embedding_file(encoder, name), mmap_mode="r")
        I, S = index.search(np.asarray(Q, dtype="float32"), K, p["exclude_similarity"])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, idx=I.astype(np.int32), sim=S.astype(np.float16))
        log.info("neighbours of %s: %d rows", name, len(Q))


def build(d_in=384, d=256):
    import torch
    import torch.nn as nn

    def mlp(a, b):
        return nn.Sequential(nn.LayerNorm(a), nn.Linear(a, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, b))

    class RetrievalHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = mlp(d_in, d)
            self.key = nn.Linear(d_in, d)
            self.label = nn.Embedding(2, d)
            self.T = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d, bias=False))
            self.w_s = nn.Parameter(torch.tensor(1.0))
            self.out = mlp(d, 1)

        def forward(self, q, e, y, s):
            kq, kj = self.key(q).unsqueeze(1), self.key(e)
            a = torch.softmax(-((kq - kj) ** 2).sum(-1) + self.w_s * s, dim=1)
            v = self.label(y) + self.T(kq - kj)
            return self.out(self.encode(q) + (a.unsqueeze(-1) * v).sum(1)).squeeze(-1)

    return RetrievalHead()


class Batches:
    def __init__(self, cfg):
        import torch

        self.torch, self.cfg = torch, cfg
        d = cfg.memory_dir("adapted")
        self.M = torch.tensor(np.load(d / "embeddings.npy"), device="cuda")
        self.L = torch.tensor(np.load(d / "labels.npy").astype(np.int64), device="cuda")
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            z = np.load(neighbour_file(self.cfg, name))
            E = np.load(self.cfg.embedding_file(f"seed{self.cfg['memory']['encoder_seed']}", name), mmap_mode="r")
            self.cache[name] = (E, z["idx"], z["sim"])
        return self.cache[name]

    def __call__(self, name, rows):
        torch = self.torch
        Q, I, S = self.get(name)
        idx = torch.tensor(I[rows].astype(np.int64), device="cuda")
        return (torch.tensor(np.asarray(Q[rows], dtype="float32"), device="cuda"), self.M[idx].float(), self.L[idx],
                torch.tensor(S[rows].astype("float32"), device="cuda"))


def predict(net, batches, name, rows, bs=4096):
    torch = batches.torch
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            out.append(torch.sigmoid(net(*batches(name, rows[s:s + bs]))).cpu().numpy())
    net.train()
    return np.concatenate(out).astype("float64")


def train(cfg, source):
    import torch

    batches = Batches(cfg)
    y = load_dataset(cfg, source).phishing.to_numpy().astype("float32")
    split = source_split(cfg, source)
    tr, va = split["train"], split["validation"]
    for seed in SEEDS:
        out = cfg.model_dir("retrieval_head", seed, source)
        if (out / "complete.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        net = build().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-5)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best, bad, history, t0 = np.inf, 0, [], time.monotonic()
        for epoch in range(10):
            perm = rng.permutation(tr)
            for s in range(0, len(perm), 1024):
                b = perm[s:s + 1024]
                loss = loss_fn(net(*batches(source, b)), torch.tensor(y[b], device="cuda"))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            pv = np.clip(predict(net, batches, source, va), 1e-7, 1 - 1e-7)
            val_loss = float(-np.mean(y[va] * np.log(pv) + (1 - y[va]) * np.log(1 - pv)))
            history.append({"epoch": epoch, "val_logloss": val_loss, "seconds": time.monotonic() - t0})
            if val_loss < best - 1e-5:
                best, bad = val_loss, 0
                torch.save(net.state_dict(), out / "best.pt")
            else:
                bad += 1
                if bad >= 2:
                    break
        net.load_state_dict(torch.load(out / "best.pt", map_location="cuda"))
        for split_name, targets in (("dev", [t for t in cfg.sources if t != source]), ("test", cfg.targets)):
            for target in targets:
                rows = evaluation_rows(cfg, split_name, source, target)
                save_predictions(cfg.prediction_file("retrieval_head", f"seed{seed}", split_name, source, target), rows,
                                 load_dataset(cfg, target).phishing.to_numpy()[rows], predict(net, batches, target, rows))
        write_json(out / "complete.json", {"seed": seed, "source": source, "best_val_logloss": best, "history": history,
                                           "w_s": float(net.w_s.item())})


def candidates(cfg, split, source, target):
    rows, y, s = detector_cell(cfg, split, source, target)
    heads = []
    for seed in SEEDS:
        r, yy, p = load_predictions(cfg.prediction_file("retrieval_head", f"seed{seed}", split, source, target))
        assert np.array_equal(r, rows) and np.array_equal(yy, y)
        heads.append(p)
    R = np.mean(heads, 0)
    return y, {"Retrieval head only": R, "Fine-tuned + retrieval head": (s["finetune"] + R) / 2,
               "Fine-tuned + boosted trees + memory vote": s["detector"],
               "Fine-tuned + boosted trees + retrieval head": (s["finetune"] + s["trees"] + R) / 3}


def evaluate(cfg):
    rec = []
    for split, cells in (("dev", cfg.pairs), ("test", list(cfg.transfers()))):
        for source, target in cells:
            y, cands = candidates(cfg, split, source, target)
            for name, p in cands.items():
                rec.append({"split": split, "detector": name, "source": source, "target": target, **binary_metrics(y, p)})
    df = pd.DataFrame(rec)
    means = df.groupby(["split", "detector"])[["f1", "ap", "fpr"]].mean().round(2)
    dev_ap = means.loc["dev"].ap
    selected = next(c for c in COST_ORDER if dev_ap[c] >= dev_ap.max() - 0.10)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "retrieval_head_cells.csv", index=False)
    write_json(out / "retrieval_head.json", {"means": {f"{a} | {b}": v for (a, b), v in means.to_dict(orient="index").items()},
                                             "selected_on_dev": selected})
    print(means.unstack(0).to_string())
    print("selected on the development transfers:", selected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["neighbours", "train", "evaluate"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source")
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"neighbours": lambda: neighbours(cfg), "train": lambda: train(cfg, a.source), "evaluate": lambda: evaluate(cfg)}[a.step]()
