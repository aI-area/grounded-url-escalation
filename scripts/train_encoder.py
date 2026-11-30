"""Stage I: adaptation of the sentence encoder on the labelled corpus (one run per seed).

``--objective contrastive`` is the proposed Stage I; ``--objective supervised``
trains the classification-head variant used in the Stage I ablation.
"""
import argparse

from grounded_escalation.config import load_config
from grounded_escalation.encoder import train_encoder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--objective", choices=["contrastive", "supervised"], default="contrastive")
    a = ap.parse_args()
    train_encoder(load_config(a.config), a.seed, a.objective)


if __name__ == "__main__":
    main()
