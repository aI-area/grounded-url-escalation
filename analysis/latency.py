"""Inference cost of the detector and of the full framework.

Batch mode (default): the detector of one training source scores a fixed
sample of 10,000 external test URLs in batch (median of three timed runs after
a warm-up). The cost of the full framework adds the measured language-model
time per escalated URL, weighted by the escalation rate on the test sets.

``--single``: 500 escalated test URLs (seed 0) are processed one at a time, as
a deployed service would see them. Part 1 times the detector and the evidence
retrieval of every URL; part 2 sends one unbatched language model request per
URL. Reported: median, 95th and 99th percentile of each part and of the
per-URL total. The two parts run one after the other so that the corpus
indexes and the language model never share the GPU; the times of a URL are
added afterwards. Measure on an otherwise idle GPU.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import load_dataset
from grounded_escalation.framework import Detector, Retriever, release_gpu
from grounded_escalation.knowledge import LanguageModelJudge, user_messages


def batch_mode(cfg, source, n):
    import torch

    urls = np.concatenate([load_dataset(cfg, t).url.astype(str).to_numpy() for t in cfg.targets])
    urls = urls[np.random.default_rng(0).choice(len(urls), n, replace=False)].tolist()
    detector = Detector(cfg, source)
    detector.readouts(urls[:500])
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        detector.readouts(urls)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    det_ms = 1000 * float(np.median(times)) / len(urls)

    llm = json.loads((cfg.llm_dir() / "grounded_test.json").read_text())
    summary = json.loads((cfg.results_dir() / "summary.json").read_text())
    esc = summary["test_means"]["all | Proposed"]["escalated"] / 100
    res = {"detector_ms_per_url": det_ms, "llm_ms_per_escalated_url": llm["ms_per_url"], "escalation_rate": esc,
           "framework_ms_per_url": det_ms + esc * llm["ms_per_url"]}
    res["framework_urls_per_second"] = 1000 / res["framework_ms_per_url"]
    write_json(cfg.results_dir() / "latency.json", res)
    print(res)


def single_mode(cfg, source, n, warmup=20):
    import torch

    prompts = pd.read_csv(cfg.llm_dir() / "prompts_test.csv", keep_default_na=False).sort_values(["set", "index"])
    urls = prompts.url.to_numpy()[np.sort(np.random.default_rng(0).choice(len(prompts), n, replace=False))].tolist()
    detector, retriever = Detector(cfg, source), Retriever(cfg)
    for u in urls[:warmup]:
        detector.readouts([u])
        retriever.evidence([u])
    rec, evidence = [], []
    for u in urls:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        detector.readouts([u])
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        evidence.append(retriever.evidence([u])[0])
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        rec.append({"detector_ms": 1000 * (t1 - t0), "retrieval_ms": 1000 * (t2 - t1)})
    del detector, retriever
    release_gpu()
    judge = LanguageModelJudge(cfg["llm"])
    users = user_messages(urls, evidence, cfg["llm"]["max_url_chars"])
    judge.score_messages(users[:warmup], batch=1)
    llm_ms = judge.score_messages(users, batch=1)["ms_per_request"]
    df = pd.DataFrame(rec).assign(llm_ms=llm_ms)
    df["total_ms"] = df.detector_ms + df.retrieval_ms + df.llm_ms
    q = df.quantile([0.5, 0.95, 0.99]).round(1)
    q.index = ["median", "p95", "p99"]
    df.to_csv(cfg.results_dir() / "latency_single_url.csv", index=False)
    write_json(cfg.results_dir() / "latency_single_url.json", {"urls": n, "source": source, **q.to_dict()})
    print(q.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", default="TR-2")
    ap.add_argument("--n", type=int, default=None, help="URLs (default 10,000 in batch mode, 500 with --single)")
    ap.add_argument("--single", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg.results_dir().mkdir(parents=True, exist_ok=True)
    if a.single:
        single_mode(cfg, a.source, a.n or 500)
    else:
        batch_mode(cfg, a.source, a.n or 10000)


if __name__ == "__main__":
    main()
