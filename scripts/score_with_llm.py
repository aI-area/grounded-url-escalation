"""Score the escalated URLs with the language model.

``--mode grounded`` shows the retrieved labelled examples (the proposed
framework); ``--mode url_only`` shows the URL alone (the ablation).
"""
import argparse

import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.knowledge import LanguageModelJudge


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--mode", choices=["grounded", "url_only"], default="grounded")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d = cfg.llm_dir()
    prompts = pd.read_csv(d / f"prompts_{a.split}.csv", keep_default_na=False)
    judge = LanguageModelJudge(cfg["llm"])
    evidence = prompts.evidence.tolist() if a.mode == "grounded" else None
    res = judge.score(prompts.url.tolist(), evidence)
    prompts.assign(p_llm=res["probability"])[["set", "index", "p_llm"]].to_csv(d / f"{a.mode}_{a.split}.csv", index=False)
    write_json(d / f"{a.mode}_{a.split}.json", {"rows": len(prompts), "seconds": res["seconds"],
                                                "ms_per_url": 1000 * res["seconds"] / max(1, len(prompts))})


if __name__ == "__main__":
    main()
