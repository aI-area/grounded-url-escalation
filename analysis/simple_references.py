"""Simple references trained on the same corpus.

* ``tfidf``: character 3- to 5-gram TF-IDF (2^21 hashed features) with logistic
  regression (SGD, five passes), trained on the corpus training split plus the
  training rows of each source; the regularisation is chosen from
  {1e-7, 1e-6, 1e-5} by log-loss on the corpus validation split.
* ``lookup``: majority label of the URL's host in the corpus training split
  plus the training rows of the source, otherwise of its registered domain,
  otherwise the phishing share of those rows.
* ``knn``: nearest corpus URLs in the pre-trained space; k = 1 (label of the
  nearest URL) and k = 32 (the similarity-weighted vote of readout 3).
* ``evaluate``: metrics on the 15 test transfers.

Scores are written as ``work_dir/simple/<method>_<source>/<target>.npz`` and can
be passed to other analyses as ``NAME=outputs/simple/<method>_{source}/{set}.npz``.
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.data import clean_url, load_dataset, prepare_corpus, source_split
from grounded_escalation.metrics import METRICS, binary_metrics

from dataset_overlap import host

HASH = dict(analyzer="char", ngram_range=(3, 5), n_features=2 ** 21, norm=None, alternate_sign=False,
            dtype=np.float32, lowercase=False)


def _features(urls):
    from sklearn.feature_extraction.text import HashingVectorizer

    return HashingVectorizer(**HASH).transform([clean_url(u) for u in urls])


def features(urls, workers):
    import scipy.sparse as sp

    chunks = [urls[i:i + 20000] for i in range(0, len(urls), 20000)]
    if workers <= 1:
        return sp.vstack([_features(c) for c in chunks], format="csr")
    with Pool(min(workers, len(chunks))) as p:
        return sp.vstack(p.map(_features, chunks, chunksize=1), format="csr")


def save(cfg, method, source, target, probability):
    d = load_dataset(cfg, target)
    path = cfg.work_dir / "simple" / f"{method}_{source}" / f"{target}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, row_id=d.row_id.to_numpy(), label=d.phishing.to_numpy().astype("int8"),
                        probability=np.asarray(probability, dtype="float64"))


def tfidf(cfg, workers):
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import log_loss

    corpus, split = prepare_corpus(cfg)
    u, y = corpus.url.to_numpy(), corpus.phishing.to_numpy().astype(int)
    X, V = features(u[split["train"]], workers), features(u[split["validation"]], workers)
    targets = {t: features(load_dataset(cfg, t).url.astype(str).to_numpy(), workers) for t in cfg.targets + cfg.held_out}
    for source in cfg.sources:
        d = load_dataset(cfg, source)
        tr = source_split(cfg, source)["train"]
        Xs = sp.vstack([X, features(d.url.astype(str).to_numpy()[tr], workers)], format="csr")
        ys = np.r_[y[split["train"]], d.phishing.to_numpy().astype(int)[tr]]
        tf = TfidfTransformer().fit(Xs)
        Xs, Vt = tf.transform(Xs, copy=False), tf.transform(V)
        best = None
        for alpha in (1e-7, 1e-6, 1e-5):
            m = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=5, tol=None, random_state=0).fit(Xs, ys)
            loss = log_loss(y[split["validation"]], m.predict_proba(Vt)[:, 1])
            print(source, alpha, round(loss, 5), flush=True)
            if best is None or loss < best[0]:
                best = (loss, m)
        for t, Xt in targets.items():
            save(cfg, "tfidf", source, t, best[1].predict_proba(tf.transform(Xt))[:, 1])


def lookup(cfg):
    from grounded_escalation.data import registered_domain

    memo = {}

    def domain_of(h):
        if h not in memo:
            r = registered_domain(h)
            memo[h] = h if r == "unknown" else r
        return memo[h]

    corpus, split = prepare_corpus(cfg)
    tr = corpus.iloc[split["train"]]
    for source in cfg.sources:
        d = load_dataset(cfg, source)
        rows = source_split(cfg, source)["train"]
        urls = np.r_[tr.url.to_numpy(), d.url.astype(str).to_numpy()[rows]]
        y = np.r_[tr.phishing.to_numpy(), d.phishing.to_numpy()[rows]].astype(int)
        g = pd.DataFrame({"host": [host(u) for u in urls], "y": y})
        g["domain"] = [domain_of(h) for h in g.host]
        by_host, by_domain = g.groupby("host").y.mean().to_dict(), g.groupby("domain").y.mean().to_dict()
        prior = float(y.mean())
        for t in cfg.targets + cfg.held_out:
            hs = [host(u) for u in load_dataset(cfg, t).url.astype(str)]
            p = [by_host[h] if h in by_host else by_domain.get(domain_of(h), prior) for h in hs]
            save(cfg, "lookup", source, t, p)


def knn(cfg):
    from grounded_escalation.memory import CorpusIndex

    index, m = CorpusIndex(cfg, "pretrained"), cfg["memory"]
    for t in cfg.targets + cfg.held_out:
        E = np.load(cfg.embedding_file("pretrained", t), mmap_mode="r")
        I, S = index.search(np.asarray(E, dtype="float32"), m["k"], m["exclude_similarity"])
        L = index.labels[I]
        w = np.exp((S.astype("float64") - 1.0) / m["temperature"])
        for source in cfg.sources:  # the corpus alone: identical for every source
            save(cfg, "knn1", source, t, L[:, 0].astype(float))
            save(cfg, "knn32", source, t, (w * L).sum(1) / w.sum(1))


def evaluate(cfg):
    rec = []
    for method in ("tfidf", "lookup", "knn1", "knn32"):
        for source, target in cfg.transfers():
            path = cfg.work_dir / "simple" / f"{method}_{source}" / f"{target}.npz"
            if path.exists():
                z = np.load(path)
                rec.append({"system": method, "source": source, "target": target,
                            **binary_metrics(z["label"], z["probability"])})
    df = pd.DataFrame(rec)
    df.to_csv(cfg.results_dir() / "simple_references_cells.csv", index=False)
    print(df.groupby("system", sort=False)[METRICS].mean().round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["tfidf", "lookup", "knn", "evaluate"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"tfidf": lambda: tfidf(cfg, a.workers), "lookup": lambda: lookup(cfg), "knn": lambda: knn(cfg),
     "evaluate": lambda: evaluate(cfg)}[a.step]()


if __name__ == "__main__":
    main()
