"""How Stage I changes the embedding space during training.

``train`` repeats the Stage I adaptation of one seed with the same code and
settings, saving the encoder every quarter of an epoch below
``work_dir/encoders/by_epoch_seed<seed>``. ``measure`` then reports, for the
pre-trained encoder and every checkpoint:

* on 10,000 phishing and 10,000 legitimate URLs of the corpus validation split
  (domains not seen in training): the mean cosine similarity within phishing,
  within legitimate and between the classes;
* after every full epoch, on 10,000 escalated test URLs (seed 0): the median
  similarity of the nearest corpus URL, the share with a neighbour at 0.99 or
  above and the share whose eight nearest neighbours carry both labels;
* for the encoder used in the paper, the mean absolute difference of its
  pairwise similarities between the phishing validation URLs to those of the
  re-run after the last epoch.

Output ``results/similarity_by_epoch.csv``. The re-run is an analysis only;
the encoder of the method is not replaced.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.data import clean_url, match_key, prepare_corpus
from grounded_escalation.encoder import train_encoder


def encode(model, urls):
    import torch

    e = model.encode([clean_url(u) for u in urls], batch_size=1024, show_progress_bar=False,
                     convert_to_numpy=True, normalize_embeddings=True)
    return torch.tensor(e, device="cuda")


def within(a):
    s = a @ a.T
    n = len(a)
    return float((s.sum() - s.diagonal().sum()) / (n * (n - 1)))


def neighbours(model, queries, corpus_urls, labels, k=32, chunk=500_000):
    import torch

    q = encode(model, queries).half()
    best_v = best_i = None
    for s in range(0, len(corpus_urls), chunk):
        sim = (q @ encode(model, corpus_urls[s:s + chunk]).half().T).float()
        v, i = sim.topk(k, 1)
        i = i + s
        if best_v is None:
            best_v, best_i = v, i
        else:
            vv, ii = torch.cat([best_v, v], 1), torch.cat([best_i, i], 1)
            t = vv.topk(k, 1)
            best_v, best_i = t.values, torch.gather(ii, 1, t.indices)
    top, mixed = [], []
    for u, vs, ix in zip(queries, best_v.cpu().numpy(), best_i.cpu().numpy()):
        kept = [(v, labels[x]) for v, x in zip(vs, ix) if match_key(corpus_urls[x]) != match_key(u)]
        top.append(kept[0][0])
        mixed.append(len({y for _, y in kept[:8]}) == 2)
    top = np.array(top)
    return {"nearest_median": float(np.median(top)), "nearest_ge_0.99": 100 * float((top >= 0.99).mean()),
            "mixed_labels_top8": 100 * float(np.mean(mixed))}


def measure(cfg, seed, out):
    from sentence_transformers import SentenceTransformer

    corpus, split = prepare_corpus(cfg)
    rng = np.random.default_rng(0)
    va = corpus.iloc[split["validation"]]
    P = rng.choice(va[va.phishing == 1].url.to_numpy(), 10000, replace=False)
    L = rng.choice(va[va.phishing == 0].url.to_numpy(), 10000, replace=False)
    train = np.sort(split["train"])
    corpus_urls, labels = corpus.url.to_numpy()[train], corpus.phishing.to_numpy()[train]
    esc = pd.read_csv(cfg.llm_dir() / "prompts_test.csv", usecols=["set", "index", "url"], keep_default_na=False)
    esc = esc.sort_values(["set", "index"]).reset_index(drop=True)
    Q = esc.url.to_numpy()[np.sort(rng.choice(len(esc), min(10000, len(esc)), replace=False))]

    stages = [("0.0", cfg.encoder_path("pretrained"))]
    stages += sorted(((p.name[1:], str(p)) for p in out.glob("e*") if p.is_dir()), key=lambda x: float(x[0]))
    stages.append(("paper", cfg.encoder_path(f"seed{seed}")))
    rec, final = [], None
    for name, path in stages:
        m = SentenceTransformer(path, device="cuda")
        m.max_seq_length = cfg["encoder"]["max_seq_length"]
        a, b = encode(m, P), encode(m, L)
        row = {"stage": name, "within_phishing": within(a), "within_legitimate": within(b),
               "between": float((a @ b.T).mean())}
        if name in ("0.0", "1.0", "2.0", "3.0", "paper"):
            row.update(neighbours(m, Q, corpus_urls, labels))
        if name == f"{cfg['encoder']['epochs']}.0":
            final = a
        if name == "paper" and final is not None:
            row["mean_abs_difference_to_rerun"] = float((a @ a.T - final @ final.T).abs().mean())
        rec.append(row)
        print(row, flush=True)
        del m
    df = pd.DataFrame(rec)
    cfg.results_dir().mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.results_dir() / "similarity_by_epoch.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "measure"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = cfg.work_dir / "encoders" / f"by_epoch_seed{a.seed}"
    if a.step == "train":
        train_encoder(cfg, a.seed, checkpoints_per_epoch=4, out=out)
    else:
        measure(cfg, a.seed, out)


if __name__ == "__main__":
    main()
