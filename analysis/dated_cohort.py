"""Temporal check of the language model's knowledge on a dated cohort.

Phishing URLs from the PhishTank ``online-valid`` export are split by
submission date into PRE (up to 2023-12-31), GAP (2024-01-01 to 2024-09-30)
and POST (from 2024-10-01, after the language model's release). Legitimate
URLs are 5,000 hosts drawn at random (seed 0) from each of three Tranco rank
bands (1-10k, 10k-100k, 100k-1M). URL strings only are used; no page is
visited. Rows whose exact URL occurs in any training set, test set or the
corpus are excluded; hosts that occur anywhere in those data are flagged.

Steps:
    python analysis/dated_cohort.py build --phishtank data/cohort/online-valid.csv.gz \
                                          --tranco data/cohort/top-1m.csv.zip
    python analysis/dated_cohort.py flags
    python analysis/dated_cohort.py score
    python analysis/dated_cohort.py analyze [--baseline NAME=FILE]

``--baseline`` adds a baseline scored on the cohort, e.g. the output of
``baselines/domurls_bert.py score``.
"""
import argparse
import csv
import gzip
import io
import random
import zipfile
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import load_dataset, prepare_corpus
from grounded_escalation.detector import escalation_mask
from grounded_escalation.evaluation import collect, fit_stackers
from grounded_escalation.framework import Detector, Retriever, release_gpu
from grounded_escalation.knowledge import LanguageModelJudge
from grounded_escalation.stacking import combine


def cohort_dir(cfg):
    return cfg.work_dir / "cohort"


def build(cfg, phishtank, tranco):
    rows, seen = [], set()
    with gzip.open(phishtank) as fh:
        for x in csv.DictReader(io.TextIOWrapper(fh, encoding="utf8", errors="ignore")):
            u, day = x["url"].strip(), x["submission_time"][:10]
            if not u or u in seen or x["verified"] != "yes":
                continue
            seen.add(u)
            stratum = "PRE" if day <= "2023-12-31" else "GAP" if day <= "2024-09-30" else "POST"
            rows.append((u, 1, stratum, day, ""))
    with zipfile.ZipFile(tranco) as z:
        ranked = [line.strip().split(",") for line in io.TextIOWrapper(z.open("top-1m.csv"), encoding="utf8")]
    rng = random.Random(0)
    for band, lo, hi in (("1-10k", 0, 10_000), ("10k-100k", 10_000, 100_000), ("100k-1M", 100_000, len(ranked))):
        for rank, domain in rng.sample(ranked[lo:hi], 5000):
            u = "https://" + domain + "/"
            if u not in seen:
                seen.add(u)
                rows.append((u, 0, "BENIGN", "", f"{band}:{rank}"))
    df = pd.DataFrame(rows, columns=["url", "phishing", "stratum", "submission_date", "tranco"])
    df.insert(0, "row_id", np.arange(len(df)))
    cohort_dir(cfg).mkdir(parents=True, exist_ok=True)
    df.to_csv(cohort_dir(cfg) / "cohort.csv", index=False)
    print(df.stratum.value_counts().to_string())


def host(url):
    s = url if "://" in url else "http://" + url
    try:
        h = urlsplit(s).netloc.lower().split("@")[-1].split(":")[0]
    except ValueError:
        return ""
    return h[4:] if h.startswith("www.") else h


def load_cohort(cfg):
    return pd.read_csv(cohort_dir(cfg) / "cohort.csv", keep_default_na=False)


def flags(cfg):
    df = load_cohort(cfg)
    urls = set()
    for name in cfg.sources + cfg.targets:
        urls.update(load_dataset(cfg, name).url.astype(str))
    corpus, _ = prepare_corpus(cfg)
    urls.update(corpus.url.astype(str))
    hosts = {host(u) for u in urls} - {""}
    df["seen_exact"] = [int(u in urls) for u in df.url]
    df["seen_host"] = [int(host(u) in hosts) for u in df.url]
    df[["row_id", "seen_exact", "seen_host"]].to_csv(cohort_dir(cfg) / "flags.csv", index=False)
    print(df.groupby("stratum")[["seen_exact", "seen_host"]].mean().round(3).to_string())


def score(cfg):
    df = load_cohort(cfg).merge(pd.read_csv(cohort_dir(cfg) / "flags.csv"), on="row_id")
    df = df[df.seen_exact == 0].reset_index(drop=True)
    urls = df.url.astype(str).tolist()
    tau = cfg["gate"]["tau"]
    escalated = np.zeros(len(df), bool)
    for source in cfg.sources:
        detector = Detector(cfg, source)
        df[f"detector_{source}"] = detector.readouts(urls)["detector"]
        del detector
        release_gpu()
        escalated |= escalation_mask(df[f"detector_{source}"].to_numpy(), tau)
    selected = df.url[escalated].astype(str).tolist()
    retriever = Retriever(cfg)
    evidence = retriever.evidence(selected)
    del retriever
    release_gpu()
    judge = LanguageModelJudge(cfg["llm"])
    for mode, ev in (("url_only", None), ("grounded", evidence)):
        p = np.full(len(df), 0.5)
        p[escalated] = judge.score(selected, ev)["probability"]
        df[f"llm_{mode}"] = p
    df["escalated_any"] = escalated
    df.drop(columns=["url"]).to_csv(cohort_dir(cfg) / "scores.csv", index=False)


def f1(y, q):
    tp, fp, fn = (q & (y == 1)).sum(), (q & (y == 0)).sum(), (~q & (y == 1)).sum()
    return 100 * 2 * tp / max(1, 2 * tp + fp + fn)


def analyze(cfg, baselines):
    tau, C, clip = cfg["gate"]["tau"], cfg["stacking"]["C"], cfg["stacking"]["clip"]
    stackers = fit_stackers(collect(cfg, "dev", tau), C, clip, cfg["stacking"].get("exclude_known_urls", True))
    df = pd.read_csv(cohort_dir(cfg) / "scores.csv", keep_default_na=False)
    for name, path in baselines.items():
        z = np.load(path)  # row_id plus one probability array per training source
        for source in cfg.sources:
            df[f"{name}_{source}"] = df.row_id.map(dict(zip(z["row_id"].tolist(), z[source].tolist())))
    y = df.phishing.to_numpy()
    st = df.stratum.to_numpy()
    res = {"rows": df.stratum.value_counts().to_dict()}
    g = df.llm_grounded.to_numpy() >= 0.5
    esc = df.escalated_any.astype(bool).to_numpy()
    res["grounded_llm_recall_on_escalated"] = {k: 100 * float(g[esc & (st == k)].mean()) for k in ("PRE", "GAP", "POST")}
    rec = []
    for subset, mask in (("all hosts", np.ones(len(df), bool)), ("hosts absent from all data", df.seen_host.to_numpy() == 0)):
        ev = mask & ((st == "POST") | (st == "BENIGN"))
        for source in cfg.sources:
            p = df[f"detector_{source}"].to_numpy()
            e = escalation_mask(p, tau)
            systems = {"Detector": p,
                       "URL-only": combine(p, df.llm_url_only.to_numpy(), e, stackers["url_only"], clip),
                       "Full": combine(p, df.llm_grounded.to_numpy(), e, stackers["grounded"], clip)}
            for name in baselines:
                systems[name] = df[f"{name}_{source}"].to_numpy()
            for name, s in systems.items():
                q = s[ev] >= 0.5
                yy = y[ev]
                rec.append({"subset": subset, "source": source, "system": name, "f1": f1(yy, q),
                            "recall": 100 * q[yy == 1].mean(), "fpr": 100 * q[yy == 0].mean(),
                            "n_phishing": int((yy == 1).sum()), "n_legitimate": int((yy == 0).sum())})
    table = pd.DataFrame(rec)
    table.to_csv(cfg.results_dir() / "cohort_table.csv", index=False)
    write_json(cfg.results_dir() / "cohort.json", res)
    print(res)
    print(table.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "flags", "score", "analyze"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--phishtank")
    ap.add_argument("--tranco")
    ap.add_argument("--baseline", action="append", default=[], help="NAME=FILE with row_id and per-source probabilities")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg.results_dir().mkdir(parents=True, exist_ok=True)
    if a.step == "build":
        build(cfg, a.phishtank, a.tranco)
    elif a.step == "flags":
        flags(cfg)
    elif a.step == "score":
        score(cfg)
    else:
        analyze(cfg, dict(b.split("=", 1) for b in a.baseline))
