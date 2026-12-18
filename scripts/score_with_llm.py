"""Score the escalated URLs with the language model.

``--mode grounded`` shows the retrieved labelled examples (the proposed
framework); ``--mode url_only`` shows the URL alone (the ablation).
``--prompts NAME`` scores ``prompts_<split>_<NAME>.csv`` (written by
``retrieve_evidence.py --detector``) instead of ``prompts_<split>.csv``.
"""
import argparse

import pandas as pd

from grounded_escalation.config import load_config, write_json
from grounded_escalation.knowledge import LanguageModelJudge


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--mode", choices=["grounded", "url_only"], default="grounded")
    ap.add_argument("--prompts", default=None, metavar="NAME")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d = cfg.llm_dir()
    suffix = f"_{a.prompts}" if a.prompts else ""
    prompts = pd.read_csv(d / f"prompts_{a.split}{suffix}.csv", keep_default_na=False)
    out = d / f"{a.mode}_{a.split}{suffix}"
    if not len(prompts):
        pd.DataFrame(columns=["set", "index", "p_llm"]).to_csv(f"{out}.csv", index=False)
        return
    judge = LanguageModelJudge(cfg["llm"])
    evidence = prompts.evidence.tolist() if a.mode == "grounded" else None
    res = judge.score(prompts.url.tolist(), evidence)
    prompts.assign(p_llm=res["probability"])[["set", "index", "p_llm"]].to_csv(f"{out}.csv", index=False)
    write_json(f"{out}.json", {"rows": len(prompts), "seconds": res["seconds"],
                               "ms_per_url": 1000 * res["seconds"] / max(1, len(prompts))})


if __name__ == "__main__":
    main()
