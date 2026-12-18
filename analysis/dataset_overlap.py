"""Overlap between the labelled corpus and every dataset.

For every training source, test set and held-out test set: the share of URLs
that occur in the corpus training split (ignoring the scheme, ``www.`` and a
final slash), the share whose host occurs there, the share whose registered
domain occurs in the corpus, and, for the test sets, the share whose nearest
corpus URL in the pre-trained space reaches a cosine similarity of 0.95 (no
exclusion of near-identical entries). Also reported: overlap between the
training sources, the share of development URLs found in the corpus or in the
training source, and corpus URLs that carry both labels.

Surface cues of the test sets: the ROC AUC of single cues (URL length, scheme
present, ``https``, path depth; max(AUC, 1 - AUC)), the number of registered
domains, the share of URLs from the ten most frequent ones and the rows left
with at most ten URLs per domain (``results/surface_cues.csv``).

``--no-gpu`` skips the near-neighbour column. Output ``results/overlap.csv``
and ``results/overlap.json``.
"""
import argparse
import re

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import (calibration_keep, corpus_domains, dev_rows, load_dataset, match_key,
                                      prepare_corpus)


def host(url: str) -> str:
    h = re.split(r"[/?#\\]", match_key(url), maxsplit=1)[0].split("@")[-1]
    return re.sub(r":\d*$", "", h)


def surface_cues(cfg) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    rec = []
    for name in cfg.targets + cfg.held_out:
        d = load_dataset(cfg, name)
        y = d.phishing.to_numpy().astype(int)
        raw = d.url.astype(str).str.strip().str.lower()
        key = raw.map(match_key)
        cues = {"length": key.str.len(), "scheme_present": raw.str.match(r"^[a-z][a-z0-9+.-]*://").astype(int),
                "https": raw.str.startswith("https").astype(int), "path_depth": key.str.count("/")}
        vc = d.domain.astype(str).value_counts()
        rec.append({"dataset": name, **{f"auc_{c}": round(max(roc_auc_score(y, v), 1 - roc_auc_score(y, v)), 3)
                                        for c, v in cues.items()},
                    "domains": int(len(vc)), "top10_share": round(100 * vc.head(10).sum() / len(d), 1),
                    "rows_at_most_10_per_domain": int(np.minimum(vc, 10).sum())})
    return pd.DataFrame(rec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    corpus, split = prepare_corpus(cfg)
    train = corpus.iloc[np.sort(split["train"])]
    keys = train.url.map(match_key)
    labels = train.phishing.to_numpy()
    by_key = pd.Series(labels).groupby(keys.to_numpy()).agg(["min", "max"])
    conflicting = by_key.index[by_key["min"] != by_key["max"]]
    key_set, host_set, domains = set(keys), set(map(host, train.url)), corpus_domains(cfg)
    summary = {"corpus_training_urls": len(train), "phishing_share": float(labels.mean()),
               "distinct_normalised_urls": int(len(by_key)), "urls_with_both_labels": int(len(conflicting))}

    index = None
    if not a.no_gpu:
        from grounded_escalation.memory import CorpusIndex
        index = CorpusIndex(cfg, "pretrained")
    rec = []
    for name in cfg.sources + cfg.targets + cfg.held_out:
        d = load_dataset(cfg, name)
        k = d.url.astype(str).map(match_key)
        row = {"dataset": name, "rows": len(d),
               "url_in_corpus": 100 * k.isin(key_set).mean(),
               "host_in_corpus": 100 * float(np.mean([host(u) in host_set for u in d.url.astype(str)])),
               "domain_in_corpus": 100 * d.domain.astype(str).isin(domains).mean()}
        if index is not None and name in cfg.targets:
            E = np.load(cfg.embedding_file("pretrained", name), mmap_mode="r")
            _, S = index.search(np.asarray(E, dtype="float32"), 1, exclude=2.0)
            row["near_neighbour_0.95"] = 100 * float((S[:, 0] >= 0.95).mean())
        rec.append(row)
    sets = {s: set(load_dataset(cfg, s).url.astype(str).map(match_key)) for s in cfg.sources}
    summary["source_overlap"] = {f"{x} & {y}": {"urls": len(sets[x] & sets[y]),
                                                "share_of_smaller": 100 * len(sets[x] & sets[y]) / min(len(sets[x]), len(sets[y]))}
                                 for x in sets for y in sets if x < y}
    summary["development_rows"] = {}
    for source, target in cfg.pairs:
        rows = dev_rows(cfg, source, target)
        keep = calibration_keep(cfg, source, target, rows)
        summary["development_rows"][f"{source} -> {target}"] = {"rows": int(len(rows)), "known_urls": int((~keep).sum())}
    df = pd.DataFrame(rec).round(2)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "overlap.csv", index=False)
    surface_cues(cfg).to_csv(out / "surface_cues.csv", index=False)
    write_json(out / "overlap.json", summary)
    print(df.to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
