"""TransURL and PMANet under the equal-data protocol (PyTorch).

Model classes and tokenisation come from the authors' implementations
(``Model_MMA.Model`` and ``Model_PMA.Model`` with their ``data_processing``
module). Their training loop is kept: cross-entropy on the third model output,
AdamW (learning rate 2e-5, weight decay 1e-4), their 80/20 split of the source
(``np.random.seed(2020)`` shuffle), 3 epochs and the checkpoint with the best
validation accuracy. Stage A runs the same loop over the shuffled corpus
training split for 3 epochs and keeps the final weights.

Both models build their attention module with fresh random weights inside
``forward``, as in the published code; a fixed seed is set before scoring each
evaluation set so that scores are reproducible.

Usage:
    python baselines/torch_models.py stage_a transurl
    python baselines/torch_models.py stage_b transurl --arm equal_data --source TR-1
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

SETTINGS = {"transurl": dict(directory="transurl", model_file="Model_MMA.py", batch=8),
            "pmanet": dict(directory="pmanet", model_file="Model_PMA.py", batch=16)}
EPOCHS = 3
PAD = 200


def setup(cfg, name):
    d = common.third_party(cfg) / SETTINGS[name]["directory"]
    sys.path.insert(0, str(d))
    dp = common.load_module(f"{name}_data_processing", d / "data_processing.py")
    mm = common.load_module(f"{name}_model", d / SETTINGS[name]["model_file"])
    if hasattr(dp, "get_tokenizer"):
        tok = dp.get_tokenizer()
    else:
        tok = dp.BertTokenizer(vocab_file=os.path.join(dp.ABSOLUTE_BERT_PATH, "vocab.txt"))
    return mm, tok


class URLDataset(torch.utils.data.Dataset):
    """Their tokenisation: [CLS] + tokens + [SEP], padded to 200, padding type id 1."""

    def __init__(self, urls, labels, tok):
        self.urls, self.labels, self.tok = urls, labels, tok

    def __len__(self):
        return len(self.urls)

    def __getitem__(self, i):
        ids = self.tok.convert_tokens_to_ids(["[CLS]"] + self.tok.tokenize(str(self.urls[i])) + ["[SEP]"])
        types, masks = [0] * len(ids), [1] * len(ids)
        if len(ids) < PAD:
            n = PAD - len(ids)
            types += [1] * n
            masks += [0] * n
            ids += [0] * n
        else:
            ids, types, masks = ids[:PAD], types[:PAD], masks[:PAD]
        return torch.tensor(ids), torch.tensor(types), torch.tensor(masks), torch.tensor(int(self.labels[i]))


def loader(urls, labels, tok, batch, shuffle, seed=42):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(URLDataset(urls, labels, tok), batch_size=batch, shuffle=shuffle,
                                       generator=g, num_workers=0)


def train_epoch(model, dl, opt, deadline):
    model.train()
    steps, hit = 0, False
    for x1, x2, x3, y in dl:
        if time.monotonic() >= deadline:
            hit = True
            break
        _, _, logits = model([x1.cuda(), x2.cuda(), x3.cuda()])
        model.zero_grad()
        F.cross_entropy(logits, y.cuda().view(-1)).backward()
        opt.step()
        steps += 1
    return steps, hit


@torch.no_grad()
def predict(model, dl):
    model.eval()
    out = []
    for x1, x2, x3, _ in dl:
        _, _, logits = model([x1.cuda(), x2.cuda(), x3.cuda()])
        out.append(F.softmax(logits, dim=1)[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def stage_a(cfg, name, smoke):
    """Corpus training with a resume file every 20,000 batches."""
    d = common.output_dir(cfg, name) / "stage_a"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "complete.json").exists():
        return
    seed = cfg["baselines"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    mm, tok = setup(cfg, name)
    urls, labels, _ = common.corpus(cfg, smoke)
    model = mm.Model().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    batch = SETTINGS[name]["batch"]
    epochs, seconds = common.stage_a_budget(cfg, name)
    epochs = 1 if smoke else epochs
    resume = d / "resume.pt"
    epoch = position = steps = 0
    prior = 0.0
    if resume.exists():
        st = torch.load(resume, map_location="cuda")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        epoch, position, steps, prior = st["epoch"], st["position"], st["steps"], st["seconds"]
    t0 = time.monotonic()
    deadline = t0 + (60.0 if smoke else seconds)
    hit = False
    while epoch < epochs and not hit:
        model.train()
        for x1, x2, x3, y in loader(urls[position * batch:], labels[position * batch:], tok, batch, shuffle=False):
            if time.monotonic() >= deadline:
                hit = True
                break
            _, _, logits = model([x1.cuda(), x2.cuda(), x3.cuda()])
            model.zero_grad()
            F.cross_entropy(logits, y.cuda().view(-1)).backward()
            opt.step()
            position += 1
            steps += 1
            if position % 20000 == 0 and not smoke:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "position": position,
                            "steps": steps, "seconds": prior + time.monotonic() - t0}, str(resume) + ".tmp")
                os.replace(str(resume) + ".tmp", resume)
        if not hit:
            epoch += 1
            position = 0
    torch.save(model.state_dict(), d / "weights.pt")
    common.write_json(d / "complete.json", {"model": name, "corpus_rows": int(len(labels)), "steps": steps,
                                            "epochs_completed": epoch, "time_cap_hit": hit,
                                            "seconds": prior + time.monotonic() - t0, "seed": seed, "smoke": smoke})
    resume.unlink(missing_ok=True)


def stage_b(cfg, name, arm, src, smoke):
    base = common.output_dir(cfg, name)
    out = base / f"{arm}_{src}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    torch.manual_seed(cfg["baselines"]["seed"])
    mm, tok = setup(cfg, name)
    urls, labels, _ = common.source(cfg, src, smoke)
    order = list(range(len(labels)))
    np.random.seed(2020)
    np.random.shuffle(order)
    cut = int(len(labels) * 0.8)
    tr, va = np.asarray(order[:cut]), np.asarray(order[cut:])
    model = mm.Model().cuda()
    if arm == "equal_data":
        model.load_state_dict(torch.load(base / "stage_a" / "weights.pt", map_location="cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    batch = SETTINGS[name]["batch"]
    dl_train = loader(urls[tr], labels[tr], tok, batch, shuffle=True)
    dl_val = loader(urls[va], labels[va], tok, batch, shuffle=False)
    t0 = time.monotonic()
    deadline = t0 + (120.0 if smoke else common.stage_b_seconds(cfg))
    best_acc, best, history, hit = -1.0, None, [], False
    for epoch in range(1, (1 if smoke else EPOCHS) + 1):
        steps, hit = train_epoch(model, dl_train, opt, deadline)
        torch.manual_seed(1000 + epoch)
        acc = float(((predict(model, dl_val) >= 0.5).astype(int) == labels[va]).mean())
        history.append({"epoch": epoch, "steps": steps, "val_accuracy": acc, "time_cap_hit": hit})
        if acc > best_acc:
            best_acc = acc
            best = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        if hit:
            break
    model.load_state_dict(best)
    torch.save(best, out / "weights.pt")
    for set_name, frame, rows in common.evaluation_sets(cfg, src, smoke):
        torch.manual_seed(0)
        p = predict(model, loader(frame.url.to_numpy()[rows].astype(str), frame.phishing.to_numpy()[rows], tok, 64, False))
        common.save_scores(out, set_name, frame, rows, p)
    common.write_json(out / "complete.json", {"model": name, "arm": arm, "source": src, "train_rows": int(len(tr)),
                                              "val_rows": int(len(va)), "history": history, "best_val_accuracy": best_acc,
                                              "seconds": time.monotonic() - t0, "smoke": smoke})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["stage_a", "stage_b"])
    ap.add_argument("model", choices=list(SETTINGS))
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--arm", choices=common.ARMS)
    ap.add_argument("--source")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the installation")
    a = ap.parse_args()
    cfg = common.config(a.config)
    if a.step == "stage_a":
        stage_a(cfg, a.model, a.smoke)
    else:
        stage_b(cfg, a.model, a.arm, a.source, a.smoke)
