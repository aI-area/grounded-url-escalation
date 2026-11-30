"""Inference cost of the detector and of the full framework.

The detector of one training source scores a fixed sample of 10,000 external
test URLs in batch (median of three timed runs after a warm-up). The cost of
the full framework adds the measured language-model time per escalated URL,
weighted by the escalation rate on the test sets.
"""
import argparse
import json
import time

import numpy as np

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import load_dataset
from grounded_escalation.framework import Detector


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", default="TR-2")
    ap.add_argument("--n", type=int, default=10000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    import torch

    urls = np.concatenate([load_dataset(cfg, t).url.astype(str).to_numpy() for t in cfg.targets])
    urls = urls[np.random.default_rng(0).choice(len(urls), a.n, replace=False)].tolist()
    detector = Detector(cfg, a.source)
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


if __name__ == "__main__":
    main()
