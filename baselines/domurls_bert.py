"""DomURLs_BERT under the equal-data protocol.

Stage A trains the authors' classifier (``PLMEncoder``: pooled output, dropout
0.2, two-way linear layer) on the shuffled corpus training split with their
optimiser settings (AdamW, learning rate 1e-5, weight decay 1e-3 except on
biases and LayerNorm, fp16, gradient clipping at 1, batch 128, their
``split_url`` preprocessing and tokenizer, maximum length 128) for a fixed
wall-time budget, keeping the final weights.

Stage B follows the authors' ``main_plm.py`` training mode on each training
source: a 10% registered-domain dev split, up to 10 epochs, early stopping on
validation loss (patience 5, minimum delta 0.001), the best checkpoint by
validation loss, seed 3407 and a freshly initialised head in both arms.

Usage:
    python baselines/domurls_bert.py stage_a
    python baselines/domurls_bert.py stage_b --arm equal_data --source TR-1
"""
import argparse
import os
import sys
import time
from argparse import Namespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

MODEL = "domurls_bert"


def _imports(cfg):
    d = common.third_party(cfg) / "DomURLs_BERT"
    sys.path.insert(0, str(d))
    from data_utils.bertdataset import BERTDataset
    from models.plm import PLMEncoder
    return d, BERTDataset, PLMEncoder


def param_groups(model, weight_decay):
    no_decay = ["bias", "LayerNorm.weight"]
    return [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], "weight_decay": weight_decay},
            {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0}]


def stage_a(cfg, smoke):
    d, BERTDataset, PLMEncoder = _imports(cfg)
    public = d / "local_models" / "DomURLs_BERT"
    # The directory name must contain "DomURLs_BERT" so that BERTDataset applies split_url preprocessing.
    out = common.output_dir(cfg, MODEL) / "stage_a" / "DomURLs_BERT_equal_data"
    if (out / "complete.json").exists():
        return
    seed = cfg["baselines"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    urls, labels, _ = common.corpus(cfg, smoke)
    max_epochs, budget = common.stage_a_budget(cfg, MODEL)
    budget = 60.0 if smoke else budget
    if max_epochs is None and budget == float("inf"):
        raise ValueError("DomURLs_BERT Stage A needs an epoch count or a time cap")
    ds = BERTDataset(texts=urls, labels=labels, max_length=128, pretrained_path=str(public))
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=8, pin_memory=True, drop_last=True)
    model = PLMEncoder(output_size=2, drop_prob=0.2, pretrained_path=str(public)).cuda().train()
    opt = torch.optim.AdamW(param_groups(model, 1e-3), lr=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    loss_fn = torch.nn.CrossEntropyLoss()
    start = time.monotonic()
    steps = seen = epochs = 0
    losses = []
    expired = False
    while not expired and (max_epochs is None or epochs < max_epochs):
        epochs += 1
        for x, y in dl:
            if time.monotonic() - start >= budget:
                expired = True
                break
            x = {k: v.cuda(non_blocking=True) for k, v in x.items()}
            y = y.cuda().long()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(**x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            steps += 1
            seen += len(y)
            losses.append(float(loss))
    out.mkdir(parents=True, exist_ok=True)
    model.transformer.save_pretrained(out)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(str(public), local_files_only=True).save_pretrained(out)
    common.write_json(out / "complete.json", {"steps": steps, "urls_seen": seen, "epochs_started": epochs,
                                              "corpus_rows": int(len(labels)), "seconds": time.monotonic() - start,
                                              "budget_seconds": budget, "max_epochs": max_epochs, "seed": seed,
                                              "smoke": smoke,
                                              "final_loss": float(np.mean(losses[-2000:])) if losses else None})


def stage_b(cfg, arm, src, smoke):
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    d, BERTDataset, PLMEncoder = _imports(cfg)
    from main_plm import split_source_dataframe
    from module.pl_module import BaseModel

    base = common.output_dir(cfg, MODEL)
    out = base / f"{arm}_{src}"
    if (out / "complete.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    pretrained = str(d / "local_models" / "DomURLs_BERT") if arm == "source_only" else str(base / "stage_a" / "DomURLs_BERT_equal_data")
    pl.seed_everything(3407)
    urls, labels, _ = common.source(cfg, src, smoke)
    import pandas as pd
    frame = pd.DataFrame({"url": urls, "phishing": labels})
    train_df, dev_df = split_source_dataframe(frame, "url", "phishing", random_seed=3407, dev_size=0.10)

    def loader(f, shuffle, drop):
        ds = BERTDataset(texts=f.url.astype(str).values, labels=f.phishing.values.astype(int), max_length=128,
                         pretrained_path=pretrained)
        return torch.utils.data.DataLoader(ds, batch_size=128, shuffle=shuffle, num_workers=6, pin_memory=True, drop_last=drop)

    hp = Namespace(lr=1e-5, weight_decay=1e-3, epochs=1 if smoke else 10)
    lit = BaseModel(classifier=PLMEncoder(output_size=2, drop_prob=0.2, pretrained_path=pretrained), num_classes=2,
                    criterion=torch.nn.CrossEntropyLoss(), config=hp, names=["0", "1"])
    checkpoint = ModelCheckpoint(dirpath=str(out / "checkpoint"), monitor="val_loss", filename="best")
    stopper = EarlyStopping(monitor="val_loss", min_delta=0.001, patience=5)
    t0 = time.monotonic()
    trainer = pl.Trainer(max_epochs=hp.epochs, devices=1, accelerator="gpu", logger=False, callbacks=[checkpoint, stopper],
                         deterministic=True, precision="16", gradient_clip_val=1, enable_progress_bar=False)
    trainer.fit(lit, train_dataloaders=loader(train_df, True, True), val_dataloaders=loader(dev_df, False, False))
    state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    lit.load_state_dict(state)
    model = lit.classifier.cuda().eval()
    for set_name, frame_e, rows in common.evaluation_sets(cfg, src, smoke):
        f = pd.DataFrame({"url": frame_e.url.to_numpy()[rows].astype(str), "phishing": frame_e.phishing.to_numpy()[rows]})
        probs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _ in loader(f, False, False):
                probs.append(torch.softmax(model(**{k: v.cuda() for k, v in x.items()}).float(), dim=1)[:, 1].cpu().numpy())
        common.save_scores(out, set_name, frame_e, rows, np.concatenate(probs))
    torch.save(lit.classifier.state_dict(), out / "model_state.pt")
    common.write_json(out / "complete.json", {"arm": arm, "source": src, "train_rows": int(len(train_df)),
                                              "dev_rows": int(len(dev_df)), "epochs_run": int(trainer.current_epoch),
                                              "best_val_loss": float(checkpoint.best_model_score),
                                              "seconds": time.monotonic() - t0, "smoke": smoke})


def score(cfg, arm, input_csv, output):
    """Score arbitrary URLs (CSV with row_id and url) with the model of every training source."""
    import pandas as pd

    d, BERTDataset, PLMEncoder = _imports(cfg)
    base = common.output_dir(cfg, MODEL)
    pretrained = str(d / "local_models" / "DomURLs_BERT") if arm == "source_only" else str(base / "stage_a" / "DomURLs_BERT_equal_data")
    df = pd.read_csv(input_csv, keep_default_na=False)
    ds = BERTDataset(texts=df.url.astype(str).values, labels=np.zeros(len(df), dtype=int), max_length=128, pretrained_path=pretrained)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=4)
    result = {"row_id": df.row_id.to_numpy()}
    for src in cfg.sources:
        model = PLMEncoder(output_size=2, drop_prob=0.2, pretrained_path=pretrained)
        model.load_state_dict(torch.load(base / f"{arm}_{src}" / "model_state.pt", map_location="cpu"))
        model = model.cuda().eval()
        probs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _ in dl:
                probs.append(torch.softmax(model(**{k: v.cuda() for k, v in x.items()}).float(), dim=1)[:, 1].cpu().numpy())
        result[src] = np.concatenate(probs).astype("float64")
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(output, **result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["stage_a", "stage_b", "score"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--arm", choices=common.ARMS)
    ap.add_argument("--source")
    ap.add_argument("--input", help="score: CSV with row_id and url")
    ap.add_argument("--output", help="score: output .npz")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the installation")
    a = ap.parse_args()
    cfg = common.config(a.config)
    if a.step == "stage_a":
        stage_a(cfg, a.smoke)
    elif a.step == "stage_b":
        stage_b(cfg, a.arm, a.source, a.smoke)
    else:
        score(cfg, a.arm or "equal_data", a.input, a.output)
