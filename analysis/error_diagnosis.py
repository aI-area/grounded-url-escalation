"""Where do cross-dataset errors occur?

Errors of every system are broken down by URL shape (bare host name, host with
query, host with path, host with path and query) and by domain exposure (the
registered domain occurs in the training source, only in the labelled corpus,
or nowhere in the training data).

Each system is given as ``NAME=TEMPLATE``, where TEMPLATE is a path to a
prediction file containing ``{source}`` and ``{target}``; files hold the
dataset row positions (``index`` or ``row_id``), ``label`` and ``probability``.
"""
import argparse

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.data import corpus_domains, load_dataset, source_split

SHAPES = {0: "bare", 1: "bare+query", 2: "path", 3: "path+query"}


def url_shape(urls) -> np.ndarray:
    s = pd.Series(urls).astype(str).reset_index(drop=True)
    rest = s.str.replace(r"^[A-Za-z][A-Za-z0-9+.-]*://", "", regex=True)
    tail = rest.str.extract(r"^[^/?#]*(.*)$", expand=False).fillna("")
    path = tail.str.extract(r"^([^?#]*)", expand=False).fillna("").str.strip("/")
    has_query = tail.str.contains("?", regex=False).to_numpy()
    has_path = (path != "").to_numpy()
    return (2 * has_path + has_query).astype("int8")


def load(path):
    z = np.load(path)
    key = "index" if "index" in z.files else "row_id"
    o = np.argsort(z[key])
    return z[key][o], z["label"][o].astype(int), z["probability"][o].astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--system", action="append", required=True, help="NAME=TEMPLATE (repeatable)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    systems = dict(s.split("=", 1) for s in a.system)
    corpus = corpus_domains(cfg)
    source_domains = {s: set(load_dataset(cfg, s).domain.astype(str).to_numpy()[source_split(cfg, s)["train"]])
                      for s in cfg.sources}
    rec = []
    for source, target in cfg.transfers():
        df = load_dataset(cfg, target)
        shape_all = url_shape(df.url.to_numpy())
        dom_all = df.domain.astype(str).to_numpy()
        for name, template in systems.items():
            rows, y, p = load(template.format(source=source, target=target))
            shape, dom = shape_all[rows], dom_all[rows]
            in_src = pd.Series(dom).isin(source_domains[source]).to_numpy()
            in_corpus = pd.Series(dom).isin(corpus).to_numpy()
            exposure = np.where(in_src, "in source train", np.where(in_corpus, "in corpus only", "unseen"))
            q = p >= 0.5
            groups = [("shape", SHAPES[k], shape == k) for k in SHAPES]
            groups += [("exposure", g, exposure == g) for g in ("in source train", "in corpus only", "unseen")]
            groups += [("all", "all", np.ones(len(y), bool))]
            for kind, g, mask in groups:
                neg, pos = mask & (y == 0), mask & (y == 1)
                rec.append({"system": name, "source": source, "target": target, "kind": kind, "group": g,
                            "n_legitimate": int(neg.sum()), "n_phishing": int(pos.sum()),
                            "fpr": 100 * q[neg].mean() if neg.any() else np.nan,
                            "fnr": 100 * (~q[pos]).mean() if pos.any() else np.nan,
                            "confident_fp": 100 * (p[neg] >= 0.9).mean() if neg.any() else np.nan,
                            "confident_fn": 100 * (p[pos] <= 0.1).mean() if pos.any() else np.nan})
    df = pd.DataFrame(rec)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "diagnosis_cells.csv", index=False)
    means = df.groupby(["kind", "group", "system"])[["fpr", "fnr", "confident_fp", "confident_fn",
                                                      "n_legitimate", "n_phishing"]].mean().round(2)
    means.to_csv(out / "diagnosis_means.csv")
    print(means.to_string())


if __name__ == "__main__":
    main()
