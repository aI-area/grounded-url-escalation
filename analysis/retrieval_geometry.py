"""Nearest corpus neighbours of escalated test URLs in the adapted and pre-trained spaces.

Reports, for each space, the distribution of the top-1 cosine similarity, the
share of URLs with a near-duplicate neighbour (similarity >= 0.99) and the
share whose shown examples carry both labels. A space in which each class is
concentrated in a narrow region returns
near-duplicates of a single label, which restates the detector's own vote.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.framework import release_gpu
from grounded_escalation.knowledge import format_evidence
from grounded_escalation.memory import CorpusIndex


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    r = cfg["retrieval"]
    prompts = pd.read_csv(cfg.llm_dir() / "prompts_test.csv", keep_default_na=False)
    result = {"escalated_urls": int(len(prompts))}
    cfg.results_dir().mkdir(parents=True, exist_ok=True)
    spaces = {"adapted": f"seed{cfg['memory']['encoder_seed']}", "pretrained": "pretrained"}
    for space, encoder in spaces.items():
        index = CorpusIndex(cfg, space)
        top1, mixed = [], []
        for name, g in prompts.groupby("set"):
            E = np.load(cfg.embedding_file(encoder, name), mmap_mode="r")
            rows = g["index"].to_numpy()
            I, S = index.search(np.asarray(E[rows], dtype="float32"), r["candidates"], r["exclude_similarity"])
            for url, ii, ss in zip(g.url, I, S):
                ev = format_evidence(url, ii, ss, index.urls, index.labels, r["shown"], r["max_example_chars"])
                labels = [line.rsplit("— ", 1)[1].split(" ")[0] for line in ev.splitlines()]
                top1.append(float(ss[0]))
                mixed.append(len(set(labels)) == 2)
        top1 = np.array(top1)
        result[space] = {"top1_quantiles_5_25_50_75_95": np.quantile(top1, [.05, .25, .5, .75, .95]).round(4).tolist(),
                         "share_top1_ge_0.99": float((top1 >= 0.99).mean()),
                         "share_mixed_labels": float(np.mean(mixed))}
        np.save(cfg.results_dir() / f"top1_{space}.npy", top1)
        del index
        release_gpu()
    write_json(cfg.results_dir() / "retrieval_geometry.json", result)
    print(result)


if __name__ == "__main__":
    main()
