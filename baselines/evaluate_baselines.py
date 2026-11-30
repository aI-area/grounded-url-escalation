"""Per-transfer metrics of every baseline and arm.

Writes ``work_dir/results/baseline_cells.csv`` with columns
``system, arm, source, target, n, f1, ap, auc, fpr, r1`` and prints the means
and the gain of the equal-data arm over the source-only arm.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from grounded_escalation.metrics import METRICS, binary_metrics  # noqa: E402

NAMES = {"domurls_bert": "DomURLs_BERT", "bert_phishfinder": "BERT-PhishFinder", "grambeddings": "GramBeddings",
         "pmanet": "PMANet", "transurl": "TransURL", "dephides": "DEPHIDES", "stealthphisher": "StealthPhisher"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = common.config(ap.parse_args().config)
    rec = []
    for model, system in NAMES.items():
        for arm in common.ARMS:
            for source, target in cfg.transfers():
                path = cfg.work_dir / "baselines" / model / f"{arm}_{source}" / f"{target}.npz"
                if not path.exists():
                    continue
                z = np.load(path)
                rec.append({"system": system, "arm": arm, "source": source, "target": target, "n": int(len(z["label"])),
                            **binary_metrics(z["label"].astype(int), z["probability"].astype(float))})
    df = pd.DataFrame(rec)
    out = cfg.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "baseline_cells.csv", index=False)
    means = df.groupby(["system", "arm"])[METRICS].mean().round(2)
    means["cells"] = df.groupby(["system", "arm"]).size()
    print(means.to_string())
    piv = df.pivot_table(index=["source", "target"], columns=["system", "arm"], values="f1")
    for system in NAMES.values():
        if (system, "equal_data") in piv and (system, "source_only") in piv:
            d = (piv[(system, "equal_data")] - piv[(system, "source_only")]).dropna()
            print(f"{system}: equal-data minus source-only F1 = {d.mean():+.2f} ({int((d > 0).sum())}/{len(d)} transfers)")


if __name__ == "__main__":
    main()
