"""Stage II readouts 1 and 2 for one seed and one training source.

Readout 1 (``finetune``) fine-tunes the adapted encoder end to end; readout 2
(``trees``) fits gradient-boosted trees on its frozen embedding. Both write
probabilities for the development rows and for every external test set.
"""
import argparse

from grounded_escalation.config import load_config
from grounded_escalation.readouts import train_finetune, train_trees


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--readout", choices=["finetune", "trees"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--encoder-family", choices=["contrastive", "supervised", "pretrained"], default="contrastive",
                    help="embedding used by the tree readout; the alternatives serve the Stage I ablation")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.readout == "finetune":
        train_finetune(cfg, a.seed, a.source)
    else:
        train_trees(cfg, a.seed, a.source, a.encoder_family)


if __name__ == "__main__":
    main()
