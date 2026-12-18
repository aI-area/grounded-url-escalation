"""Select the escalated URLs of every development or test cell and retrieve
their labelled evidence from the corpus in the pre-trained encoder space.

A URL is escalated if the detector is uncertain about it in at least one cell;
its language model score does not depend on the training source, so each URL
is queried once.

``--detector NAME=TEMPLATE`` applies the same gate to the scores of another
detector (for example a baseline, see analysis/escalate_baseline.py) and writes
``prompts_<split>_<NAME>.csv`` for the escalated rows that have no evidence in
``prompts_<split>.csv`` yet.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import evaluation_rows
from grounded_escalation.detector import cells, escalation_mask
from grounded_escalation.evidence import retrieve
from grounded_escalation.knowledge import evidence_lines
from grounded_escalation.predictions import load_scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--detector", default=None, metavar="NAME=TEMPLATE",
                    help="gate on another detector's scores (template format: grounded_escalation.predictions)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tau = cfg["gate"]["tau"]
    out = cfg.llm_dir()
    out.mkdir(parents=True, exist_ok=True)

    need, name = {}, f"prompts_{a.split}"
    if a.detector is None:
        for source, target, rows, y, scores in cells(cfg, a.split):
            esc = escalation_mask(scores["detector"], tau)
            need.setdefault(target, set()).update(int(x) for x in rows[esc])
    else:
        tag, template = a.detector.split("=", 1)
        name += f"_{tag}"
        done = pd.read_csv(out / f"prompts_{a.split}.csv", usecols=["set", "index"])
        have = set(zip(done.set, done["index"].astype(int)))
        for source, target in (cfg.pairs if a.split == "dev" else list(cfg.transfers())):
            rows = evaluation_rows(cfg, a.split, source, target)
            p = load_scores(template, a.split, source, target, rows)
            need.setdefault(target, set()).update(
                int(x) for x in rows[escalation_mask(p, tau)] if (target, int(x)) not in have)

    found = retrieve(cfg, need)
    records = [{"set": k[0], "index": k[1], "url": u, "evidence": evidence_lines(ex)}
               for k, (u, ex, _) in found.items()]
    shown = [len(ex) for _, ex, _ in found.values()]
    top1 = [s for *_, s in found.values()]
    pd.DataFrame(records, columns=["set", "index", "url", "evidence"]).to_csv(out / f"{name}.csv", index=False)
    write_json(out / f"{name}.json", {
        "rows": len(records), "mean_examples_shown": float(np.mean(shown)) if shown else None,
        "top1_similarity_quantiles_5_50_95": np.quantile(top1, [0.05, 0.5, 0.95]).tolist() if top1 else None,
    })


if __name__ == "__main__":
    main()
