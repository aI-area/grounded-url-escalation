"""Score URLs with the trained framework of one training source.

Example:
    python scripts/predict.py --source TR-2 --input urls.txt --output scores.csv

The input is a text file with one URL per line (or a CSV with a ``url`` column).
"""
import argparse
from pathlib import Path

import pandas as pd

from grounded_escalation.config import load_config
from grounded_escalation.framework import Framework


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", required=True, help="training source whose models are used")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    path = Path(a.input)
    if path.suffix == ".csv":
        urls = pd.read_csv(path, keep_default_na=False).url.astype(str).tolist()
    else:
        urls = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    res = Framework(load_config(a.config), a.source).score(urls)
    pd.DataFrame({"url": urls, "p_detector": res["detector"], "escalated": res["escalated"],
                  "p_llm": res["llm"], "p_final": res["final"], "phishing": (res["final"] >= 0.5).astype(int)}
                 ).to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
