"""Clean the corpus, cache every dataset, build the domain-disjoint source splits
and the leakage-free development rows."""
import argparse

from grounded_escalation.config import load_config, write_json
from grounded_escalation.data import dev_rows, load_dataset, prepare_corpus, source_split
from grounded_escalation.utils import get_logger

log = get_logger("prepare")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)

    corpus, split = prepare_corpus(cfg)
    summary = {"corpus": {"rows": len(corpus), "train": len(split["train"]), "validation": len(split["validation"])}}
    for name in cfg.sources + cfg.targets + cfg.held_out:
        df = load_dataset(cfg, name)
        summary[name] = {"rows": len(df), "phishing": int(df.phishing.sum())}
        if name in cfg.sources:
            sp = source_split(cfg, name)
            summary[name].update({k: int(len(v)) for k, v in sp.items()})
    for i, j in cfg.pairs:
        summary[f"dev {i} -> {j}"] = int(len(dev_rows(cfg, i, j)))
    write_json(cfg.work_dir / "data" / "summary.json", summary)
    for k, v in summary.items():
        log.info("%s: %s", k, v)


if __name__ == "__main__":
    main()
