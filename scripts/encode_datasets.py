"""Embed every source and test set with one encoder.

``--encoder seed42`` (and seed43, seed44) gives the adapted embeddings used by
the tree readout and the corpus memory; ``--encoder pretrained`` gives the
embeddings used to retrieve evidence for the language model.
"""
import argparse

import numpy as np

from grounded_escalation.config import load_config
from grounded_escalation.data import clean_url, load_dataset
from grounded_escalation.encoder import encode
from grounded_escalation.utils import get_logger

log = get_logger("embed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--encoder", required=True, help="pretrained, seed42, seed43 or seed44")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in cfg.sources + cfg.targets + cfg.held_out:
        path = cfg.embedding_file(a.encoder, name)
        if path.exists():
            continue
        urls = [clean_url(u) for u in load_dataset(cfg, name).url]
        emb = encode(cfg.encoder_path(a.encoder), urls, max_seq_length=cfg["encoder"]["max_seq_length"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        log.info("%s %s: %s", a.encoder, name, emb.shape)


if __name__ == "__main__":
    main()
