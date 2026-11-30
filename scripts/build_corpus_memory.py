"""Embed the corpus training split in the adapted and pre-trained spaces and
compute the readout-3 (corpus memory) scores for every dataset."""
import argparse

from grounded_escalation.config import load_config
from grounded_escalation.memory import build_memory, score_memory


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    build_memory(cfg, "adapted")
    build_memory(cfg, "pretrained")
    score_memory(cfg)


if __name__ == "__main__":
    main()
