"""Held-out test sets (``datasets.held_out``, TE-6 in the paper).

These sets play no part in any fit or choice. ``score`` runs the trained
framework of every training source end to end (detector, gate, evidence,
language model with and without evidence, final stackers) on every row, once
with the URLs as given and once with every scheme replaced by ``http://``
(``--http``), a check on the scheme as a shortcut. ``evaluate`` reports, on
the primary rows (one row per normalised URL, no URL that occurs in the
corpus, a training source or a test set; ``data.held_out_rows``), the mean over
the three sources for the framework, its variants and every system given with
``--system NAME=TEMPLATE`` (``{set}`` is the held-out set), with paired 95%
intervals from 2,000 bootstrap samples of registered domains. Other views: all
rows, domains absent from / present in the corpus, at most ten URLs per
registered domain, and the ``http://`` text.

Outputs ``results/held_out_cells.csv`` and ``results/held_out_comparison.csv``.
"""
import argparse
import re

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.data import corpus_domains, held_out_rows, load_dataset
from grounded_escalation.framework import score_sources
from grounded_escalation.metrics import METRICS, binary_metrics
from grounded_escalation.predictions import load_scores, parse_systems
from grounded_escalation.utils import load_predictions, save_predictions

SYSTEMS = {"grounded": "Proposed", "url_only": "Proposed, URL-only LLM", "detector": "Proposed, detector only"}


def http(u):
    """The URL with its scheme replaced by ``http://`` (URLs without a scheme are
    unchanged; the encoders add ``http://`` to them anyway)."""
    return re.sub(r"^[A-Za-z][A-Za-z0-9+.-]*://", "http://", u)


def score(cfg, name, as_http):
    d = load_dataset(cfg, name)
    urls = d.url.astype(str).tolist()
    if as_http:
        urls = [http(u) for u in urls]
    s = score_sources(cfg, urls, modes=("grounded", "url_only"))
    rows, y = d.row_id.to_numpy(), d.phishing.to_numpy()
    tag = "held_out_http" if as_http else "held_out"
    for source in cfg.sources:
        for system, key in (("grounded", f"grounded_{source}"), ("url_only", f"url_only_{source}"),
                            ("detector", f"detector_{source}")):
            save_predictions(cfg.prediction_file(system, "final", tag, source, name), rows, y, s[key])


def domain_bootstrap(y, dom, preds, ref, resamples=2000, seed=0):
    """Paired 95% intervals of F1 and FPR differences (``ref`` minus every other
    system), resampling registered domains; each value is the mean over sources."""
    names = list(preds)
    u, inv = np.unique(dom, return_inverse=True)
    G, yy = len(u), y == 1
    pos, neg = np.bincount(inv, yy, G), np.bincount(inv, ~yy, G)
    n_src = len(next(iter(preds.values())))
    arr = np.zeros((len(names), n_src, 2, G))
    for a, n in enumerate(names):
        for b, p in enumerate(preds[n]):
            q = np.nan_to_num(p, nan=0) >= 0.5
            arr[a, b, 0] = np.bincount(inv, q & yy, G)
            arr[a, b, 1] = np.bincount(inv, q & ~yy, G)
    rng = np.random.default_rng(seed)
    boot = np.zeros((resamples, len(names), 2))
    for r in range(resamples):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        z, P, N = arr @ w, pos @ w, neg @ w
        boot[r, :, 0] = (200 * z[..., 0] / (z[..., 0] + z[..., 1] + P)).mean(1)
        boot[r, :, 1] = (100 * z[..., 1] / N).mean(1)
    f = names.index(ref)
    out = []
    for a, n in enumerate(names):
        if a != f:
            ci = {f"{m}_ci95": np.percentile(boot[:, f, k] - boot[:, a, k], [2.5, 97.5]).round(2).tolist()
                  for k, m in enumerate(("f1", "fpr"))}
            out.append({"against": n, **ci})
    return pd.DataFrame(out)


def evaluate(cfg, name, systems):
    d = load_dataset(cfg, name)
    y, dom = d.phishing.to_numpy().astype(int), d.domain.astype(str).to_numpy()
    primary = np.zeros(len(d), bool)
    primary[held_out_rows(cfg, name)] = True
    absent = ~pd.Series(dom).isin(corpus_domains(cfg)).to_numpy()
    rng = np.random.default_rng(0)
    order = rng.permutation(np.flatnonzero(primary))
    cap = np.zeros(len(d), bool)
    cap[order[(pd.Series(dom[order]).groupby(dom[order]).cumcount() < 10).to_numpy()]] = True
    views = {"primary": ("held_out", primary), "all rows": ("held_out", np.ones(len(d), bool)),
             "domain absent from corpus": ("held_out", primary & absent),
             "domain in corpus": ("held_out", primary & ~absent),
             "at most 10 URLs per domain": ("held_out", cap), "http:// text": ("held_out_http", primary)}
    preds = {}
    for tag in ("held_out", "held_out_http"):
        for system, label in SYSTEMS.items():
            files = [cfg.prediction_file(system, "final", tag, s, name) for s in cfg.sources]
            if all(f.exists() for f in files):
                preds[(label, tag)] = [load_predictions(f)[2] for f in files]
    rows = d.row_id.to_numpy()
    for label, template in systems.items():
        preds[(label, "held_out")] = [load_scores(template, "test", s, name, rows, missing=np.nan) for s in cfg.sources]
    rec = []
    for view, (tag, m) in views.items():
        for (label, t), ps in preds.items():
            if t != tag:
                continue
            for source, p in zip(cfg.sources, ps):
                k = m & ~np.isnan(p)
                rec.append({"view": view, "system": label, "source": source, "rows": int(k.sum()),
                            **binary_metrics(y[k], p[k])})
    cells = pd.DataFrame(rec)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out / "held_out_cells.csv", index=False)
    main_preds = {label: [p[primary] for p in ps] for (label, t), ps in preds.items() if t == "held_out"}
    comp = domain_bootstrap(y[primary], dom[primary], main_preds, "Proposed")
    means = cells[cells.view == "primary"].groupby("system", sort=False)[METRICS].mean()
    comp["f1_diff"] = [round(means.loc["Proposed", "f1"] - means.loc[n, "f1"], 2) for n in comp.against]
    comp["fpr_diff"] = [round(means.loc["Proposed", "fpr"] - means.loc[n, "fpr"], 2) for n in comp.against]
    comp.to_csv(out / "held_out_comparison.csv", index=False)
    print(cells.groupby(["view", "system"], sort=False)[METRICS].mean().round(2).to_string())
    print(comp.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "evaluate"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", default=None, help="held-out set (default: the first one configured)")
    ap.add_argument("--http", action="store_true", help="score the http:// text of every URL")
    ap.add_argument("--system", action="append", default=[], metavar="NAME=TEMPLATE")
    a = ap.parse_args()
    cfg = load_config(a.config)
    name = a.set or cfg.held_out[0]
    if a.step == "score":
        score(cfg, name, a.http)
    else:
        evaluate(cfg, name, parse_systems(a.system))


if __name__ == "__main__":
    main()
