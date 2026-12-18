"""Sensitivity of Stage III to the language model, the prompt and the examples.

All arms are run on one fixed sample (seed 0): 25% of the rows of every test
set and, for development, every held-out test row of the first (smallest)
training source and 25% of those of the others. Only escalated URLs are sent
to the language model; metrics are computed on all sampled rows. Every arm
refits its own stacker on the sampled development rows with the weights of the
final calibration.

Arms (prompt variants; the language model is chosen in the ``score`` step):

    K2, K4, K8, K16    number of retrieved examples shown
    alternative        a differently worded prompt (knowledge.ALTERNATIVE_PROMPT), K = 8
    no_similarity      similarity scores removed from the example lines
    permuted_within    labels permuted within each list (keeps the label majority)
    permuted_across    labels drawn from all shown labels (removes the label information)
    url_only           the URL alone
    neighbour_vote     no language model: the phishing share of the eight examples

Steps::

    python analysis/llm_sensitivity.py prompts
    python analysis/llm_sensitivity.py score --tag qwen32b                 # model of the configuration
    python analysis/llm_sensitivity.py score --tag qwen7b --model Qwen/Qwen2.5-7B-Instruct --arms K8 url_only
    python analysis/llm_sensitivity.py score --tag mistral24b --model <Mistral-Small-24B-Instruct-2501 AWQ> \\
        --quantization awq --token-ids --fix-mistral-regex --arms K8 url_only
    python analysis/llm_sensitivity.py evaluate

Outputs in ``work_dir/sensitivity`` and ``results/llm_sensitivity.csv``.
"""
import argparse
import copy

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import calibration_keep, load_dataset, source_split
from grounded_escalation.detector import cells, escalation_mask
from grounded_escalation.evidence import retrieve
from grounded_escalation.knowledge import ALTERNATIVE_PROMPT, LanguageModelJudge, evidence_lines, user_messages
from grounded_escalation.metrics import METRICS, binary_metrics
from grounded_escalation.stacking import class_restoring_weights, combine, fit_stacker

ARMS = ["K2", "K4", "K8", "K16", "alternative", "no_similarity", "permuted_within", "permuted_across", "url_only"]
DEV_FULL = 1.0      # fraction of the first training source
FRACTION = 0.25     # every other sampled set


def sample(cfg, split):
    rng = np.random.default_rng(0)
    out = {}
    names = cfg.sources if split == "dev" else cfg.targets
    for n, name in enumerate(names):
        if split == "dev":
            ids, f = np.sort(source_split(cfg, name)["test"]), (DEV_FULL if n == 0 else FRACTION)
        else:
            ids, f = np.arange(len(load_dataset(cfg, name))), FRACTION
        out[name] = np.sort(rng.choice(ids, int(round(f * len(ids))), replace=False))
    return out


def sampled_cells(cfg, split, tau):
    smp = sample(cfg, split)
    for source, target, rows, y, scores in cells(cfg, split):
        m = np.isin(rows, smp[target])
        yield source, target, rows[m], y[m], scores["detector"][m], escalation_mask(scores["detector"][m], tau)


def prompts(cfg, out):
    tau, max_url = cfg["gate"]["tau"], cfg["llm"]["max_url_chars"]
    rng = np.random.default_rng(0)
    rec, meta = [], []
    for split in ("dev", "test"):
        need = {}
        for source, target, rows, y, p, esc in sampled_cells(cfg, split, tau):
            need.setdefault(target, set()).update(int(r) for r in rows[esc])
        found = retrieve(cfg, need, shown=16)
        keys = sorted(found)
        pool = rng.permutation([lab for k in keys for _, lab, _ in found[k][1][:8]])
        at = 0
        for k in keys:
            url, ex, _ = found[k]
            ex8 = ex[:8]
            labels = [lab for _, lab, _ in ex8]
            within = [(u, int(lab), s) for (u, _, s), lab in zip(ex8, rng.permutation(labels))]
            across = [(u, int(lab), s) for (u, _, s), lab in zip(ex8, pool[at:at + len(ex8)])]
            at += len(ex8)
            ev = {"K2": evidence_lines(ex[:2]), "K4": evidence_lines(ex[:4]), "K8": evidence_lines(ex8),
                  "K16": evidence_lines(ex), "no_similarity": evidence_lines(ex8, similarity=False),
                  "permuted_within": evidence_lines(within), "permuted_across": evidence_lines(across)}
            users = {a: user_messages([url], [e], max_url)[0] for a, e in ev.items()}
            users["alternative"] = user_messages([url], [ev["K8"]], max_url, ALTERNATIVE_PROMPT)[0]
            users["url_only"] = user_messages([url], None, max_url)[0]
            for a in ARMS:
                rec.append({"arm": a, "split": split, "set": k[0], "index": k[1], "user": users[a]})
            meta.append({"split": split, "set": k[0], "index": k[1], "shown": len(ex8),
                         "phishing_share": float(np.mean(labels)) if labels else 0.5})
        print(split, "escalated sampled URLs:", len(keys))
    pd.DataFrame(rec).to_csv(out / "prompts.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "examples.csv", index=False)


def score(cfg, out, a):
    llm = copy.deepcopy(cfg["llm"])
    if a.model:
        llm.update(model=a.model, quantization=a.quantization)
    llm.update(max_model_len=a.max_model_len, token_ids=a.token_ids, fix_mistral_regex=a.fix_mistral_regex)
    df = pd.read_csv(out / "prompts.csv", keep_default_na=False)
    df = df[df.arm.isin(a.arms or ARMS)]
    path = out / f"answers_{a.tag}.csv"
    if path.exists():
        done = pd.read_csv(path)
        df = df.merge(done[["arm", "split", "set", "index"]], how="left", indicator=True)
        df = df[df._merge == "left_only"].drop(columns="_merge")
    judge = LanguageModelJudge(llm)
    for s in range(0, len(df), 4000):
        b = df.iloc[s:s + 4000]
        p = judge.score_messages(b.user.tolist())["probability"]
        b.assign(p_llm=p)[["arm", "split", "set", "index", "p_llm"]].to_csv(
            path, mode="a", header=not path.exists(), index=False)
    write_json(out / f"answers_{a.tag}.json", {"model": llm["model"], "arms": sorted(set(df.arm))})


def evaluate(cfg, out):
    tau, C, clip = cfg["gate"]["tau"], cfg["stacking"]["C"], cfg["stacking"]["clip"]
    data = {split: [dict(zip(("source", "target", "rows", "y", "p", "esc"), c)) for c in sampled_cells(cfg, split, tau)]
            for split in ("dev", "test")}
    dev_keep = {(d["source"], d["target"]): calibration_keep(cfg, d["source"], d["target"], d["rows"])
                for d in data["dev"]}
    ex = pd.read_csv(out / "examples.csv")
    answers = {("neighbour_vote", "-"): ex.rename(columns={"phishing_share": "p_llm"})}
    for f in sorted(out.glob("answers_*.csv")):
        tag = f.stem[len("answers_"):]
        for arm, g in pd.read_csv(f).groupby("arm"):
            answers[(arm, tag)] = g
    share = {(sp, s, int(i)): v for sp, s, i, v in zip(ex.split, ex.set, ex["index"], ex.phishing_share)}
    rec, agree = [], []
    for (arm, tag), g in answers.items():
        look = {(sp, s, int(i)): p for sp, s, i, p in zip(g.split, g.set, g["index"], g.p_llm)}
        llm = {}
        for split, cs in data.items():
            for d in cs:
                q = np.array([look.get((split, d["target"], int(r)), np.nan) for r in d["rows"]])
                if np.isnan(q[d["esc"]]).any():
                    raise ValueError(f"{arm} / {tag}: missing answers in {split} {d['source']} -> {d['target']}")
                llm[(split, d["source"], d["target"])] = np.nan_to_num(q, nan=0.5)
        parts = []
        for d in data["dev"]:
            rows, w = class_restoring_weights(d["y"], d["esc"], dev_keep[(d["source"], d["target"])])
            q = llm[("dev", d["source"], d["target"])]
            parts.append((d["p"][rows], q[rows], d["y"][rows], w))
        stacker = fit_stacker(parts, C, clip)
        for d in data["test"]:
            q = llm[("test", d["source"], d["target"])]
            rec.append({"arm": arm, "model": tag, "source": d["source"], "target": d["target"],
                        **binary_metrics(d["y"], combine(d["p"], q, d["esc"], stacker, clip))})
        if arm not in ("url_only", "neighbour_vote"):
            m = [(p >= 0.5) == (share[k] > 0.5) for k, p in look.items() if k in share and share[k] != 0.5]
            agree.append({"arm": arm, "model": tag, "agrees_with_majority_label": 100 * float(np.mean(m))})
    for d in data["test"]:
        rec.append({"arm": "detector only", "model": "-", "source": d["source"], "target": d["target"],
                    **binary_metrics(d["y"], d["p"])})
    df = pd.DataFrame(rec)
    df.to_csv(out / "cells.csv", index=False)
    means = df.groupby(["model", "arm"])[METRICS].mean().round(2).reset_index()
    means = means.merge(pd.DataFrame(agree), how="left", on=["arm", "model"])
    cfg.results_dir().mkdir(parents=True, exist_ok=True)
    means.to_csv(cfg.results_dir() / "llm_sensitivity.csv", index=False)
    print(means.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prompts", "score", "evaluate"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default="default", help="name of the language model run")
    ap.add_argument("--model", default=None, help="language model (default: the configured one)")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--token-ids", action="store_true")
    ap.add_argument("--fix-mistral-regex", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = cfg.work_dir / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "prompts":
        prompts(cfg, out)
    elif a.step == "score":
        score(cfg, out, a)
    else:
        evaluate(cfg, out)


if __name__ == "__main__":
    main()
