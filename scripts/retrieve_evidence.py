"""Select the escalated URLs of every development or test cell and retrieve
their labelled evidence from the corpus in the pre-trained encoder space.

A URL is escalated if the detector is uncertain about it in at least one cell;
its language model score does not depend on the training source, so each URL
is queried once.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import load_dataset
from grounded_escalation.detector import cells, escalation_mask
from grounded_escalation.knowledge import format_evidence
from grounded_escalation.memory import CorpusIndex
from grounded_escalation.utils import get_logger

log = get_logger("prompts")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    tau, r = cfg["gate"]["tau"], cfg["retrieval"]

    need = {}
    for source, target, rows, y, scores in cells(cfg, a.split):
        esc = escalation_mask(scores["detector"], tau)
        need.setdefault(target, set()).update(int(x) for x in rows[esc])

    index = CorpusIndex(cfg, "pretrained")
    corpus_urls, labels = index.urls, index.labels
    records, shown, top1 = [], [], []
    for name in sorted(need):
        rows = np.array(sorted(need[name]))
        urls = load_dataset(cfg, name).url.astype(str).to_numpy()[rows]
        Q = np.load(cfg.embedding_file("pretrained", name), mmap_mode="r")
        I, S = index.search(np.asarray(Q[rows], dtype="float32"), r["candidates"], r["exclude_similarity"])
        top1.extend(S[:, 0].tolist())
        for row, url, ii, ss in zip(rows, urls, I, S):
            ev = format_evidence(url, ii, ss, corpus_urls, labels, r["shown"], r["max_example_chars"])
            records.append({"set": name, "index": int(row), "url": url, "evidence": ev})
            shown.append(ev.count("\n") + 1 if ev else 0)
        log.info("%s: %d escalated URLs", name, len(rows))

    out = cfg.llm_dir()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / f"prompts_{a.split}.csv", index=False)
    write_json(out / f"prompts_{a.split}.json", {
        "rows": len(records), "mean_examples_shown": float(np.mean(shown)),
        "top1_similarity_quantiles_5_50_95": np.quantile(top1, [0.05, 0.5, 0.95]).tolist(),
    })


if __name__ == "__main__":
    main()
