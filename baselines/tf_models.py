"""DEPHIDES, StealthPhisher, GramBeddings and BERT-PhishFinder under the
equal-data protocol (TensorFlow 2.10).

Model-building code is imported from the authors' implementations; this
wrapper supplies the data, seeds, budgets and scoring.

Stage A trains with the authors' loss, optimiser and batch size on the shuffled
corpus training split, for the configured number of epochs or wall time, and
keeps the final weights. Data-fitted preprocessing (DEPHIDES' character
tokenizer, GramBeddings' n-gram vocabularies, StealthPhisher's feature
selection and scaler) is fitted in Stage A and reused in the equal-data arm;
the source-only arm fits it on the source as the authors do. GramBeddings'
n-gram selection in Stage A is fitted on a 1,000,000-URL random sample.

Stage B follows each author's recipe on the source: their validation split,
epoch count and early-stopping or checkpoint rule, within a wall-time cap.

Usage:
    python baselines/tf_models.py stage_a dephides
    python baselines/tf_models.py stage_b dephides --arm equal_data --source TR-1
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import tensorflow as tf  # noqa: E402


def _stub(name, **attrs):
    """Provide a placeholder for a package that the authors' module imports only
    for page fetching, which this protocol never performs."""
    if name in sys.modules:
        return
    try:
        __import__(name)
    except ImportError:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


def _refuse(*args, **kwargs):
    raise RuntimeError("network access and page parsing are disabled: URL strings only")


def _ngrams(sequence, n):
    s = list(sequence)
    return iter([tuple(s[i:i + n]) for i in range(len(s) - n + 1)])


_stub("tldextract", extract=_refuse, TLDExtract=_refuse)
_stub("requests", get=_refuse)
_stub("bs4", BeautifulSoup=_refuse)
_stub("nltk", ngrams=_ngrams)

BATCH = {"dephides": 128, "stealthphisher": 64, "grambeddings": 128, "bert_phishfinder": 32}
STAGE_B_EPOCHS = {"dephides": 20, "stealthphisher": 50, "grambeddings": 5, "bert_phishfinder": 50}


class TimeCap(tf.keras.callbacks.Callback):
    def __init__(self, seconds):
        super().__init__()
        self.seconds, self.t0, self.hit, self.steps = seconds, time.monotonic(), False, 0

    def on_train_batch_end(self, batch, logs=None):
        self.steps += 1
        if time.monotonic() - self.t0 >= self.seconds:
            self.model.stop_training = True
            self.hit = True


class EpochSave(tf.keras.callbacks.Callback):
    """Keep the weights of every epoch so that an interrupted run can resume."""

    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def on_epoch_end(self, epoch, logs=None):
        self.model.save_weights(str(self.directory / f"weights_epoch{epoch + 1}.h5"))
        record = self.directory / "epochs_done.json"
        history = json.loads(record.read_text())["history"] if record.exists() else []
        history.append({"epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()}})
        common.write_json(record, {"epochs": epoch + 1, "history": history})


class Batches(tf.keras.utils.Sequence):
    """Shuffled mini-batches from in-memory arrays."""

    def __init__(self, X, y, batch, seed=42):
        self.X, self.y, self.batch = X, y, batch
        self.rng = np.random.RandomState(seed)
        self.order = self.rng.permutation(len(y))

    def __len__(self):
        return int(np.ceil(len(self.y) / self.batch))

    def __getitem__(self, i):
        j = np.sort(self.order[i * self.batch:(i + 1) * self.batch])
        return take(self.X, j), self.y[j]

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.y))


def take(X, i):
    return [x[i] for x in X] if isinstance(X, list) else X[i]


def seed_all(seed):
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def pool_map(fn, items, n=16):
    with Pool(n) as p:
        return p.map(fn, items)


# ---------------------------------------------------------------------- DEPHIDES
class Dephides:
    def __init__(self, cfg):
        self.m = common.load_module("dephides_train", common.third_party(cfg) / "deephides" / "train.py")

    def fit_pre(self, urls, labels, d):
        from tensorflow.keras.preprocessing.text import Tokenizer
        self.tok = Tokenizer(lower=True, char_level=True, oov_token="-n-")
        self.tok.fit_on_texts(list(urls))
        pickle.dump(self.tok, open(d / "pre.pkl", "wb"))

    def load_pre(self, d):
        self.tok = pickle.load(open(d / "pre.pkl", "rb"))

    def encode(self, urls):
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        return pad_sequences(self.tok.texts_to_sequences(list(urls)), maxlen=self.m.SEQUENCE_LENGTH,
                             padding="post", truncating="post").astype("int32")

    def build(self):
        model = self.m.build_cnn_complex(len(self.tok.word_index))
        model.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(learning_rate=self.m.LEARNING_RATE),
                      metrics=["accuracy"])
        return model

    def split(self, X, y, urls):
        from sklearn.model_selection import train_test_split
        return train_test_split(np.arange(len(y)), test_size=self.m.VAL_SPLIT, random_state=42)

    def callbacks(self, checkpoint):
        return []  # final weights, as in the authors' script


# ---------------------------------------------------------------------- StealthPhisher
class StealthPhisher:
    def __init__(self, cfg):
        self.m = common.load_module("stealthphisher_train", common.third_party(cfg) / "StealthPhisher" / "train.py")
        self.features = cfg.work_dir / "baselines" / "features"

    def feats(self, which, rows=None):
        X = np.load(self.features / f"stealth_{which}.npy")
        return X if rows is None else X[rows]

    def fit_pre(self, X, y, d):
        import joblib
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        names = json.loads((self.features / "complete.json").read_text())["stealth_columns"]
        selected = self.m.perform_cspca(pd.DataFrame(X, columns=names), pd.Series(y), names)
        self.idx = [names.index(c) for c in selected]
        self.scaler = StandardScaler().fit(X[:, self.idx])
        joblib.dump((self.idx, self.scaler, selected), d / "pre.pkl")

    def load_pre(self, d):
        import joblib
        self.idx, self.scaler, _ = joblib.load(d / "pre.pkl")

    def encode(self, X):
        return self.scaler.transform(X[:, self.idx]).astype("float32")

    def build(self):
        return self.m.build_model(len(self.idx))

    def split(self, X, y, urls):
        from sklearn.model_selection import train_test_split
        i = np.arange(len(y))
        a, _ = train_test_split(i, test_size=0.2, random_state=42, stratify=y)
        return train_test_split(a, test_size=0.2, random_state=42, stratify=y[a])

    def callbacks(self, checkpoint):
        return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(str(checkpoint), save_best_only=True, save_weights_only=True)]

    def inputs(self, X):
        return [X, X]


# ---------------------------------------------------------------------- GramBeddings
class GramBeddings:
    def __init__(self, cfg):
        d = common.third_party(cfg) / "gramsbedding"
        sys.path.insert(0, str(d))
        self.ngt = common.load_module("grambeddings_ngram", d / "NGramSequenceTransformer.py")
        self.mod = common.load_module("grambeddings_model", d / "Model.py")
        self.a = dict(n=(4, 5, 6), max_features=160000, max_df=0.7, min_df=1e-06, max_len=128, embed_dim=15,
                      attention_width=10, rnn=128, char_dim=95)
        self.features = cfg.work_dir / "baselines" / "features"

    def fit_pre(self, urls, labels, d, fit_rows=None):
        a = self.a
        u, y = list(urls), np.asarray(labels)
        if fit_rows is not None:
            u, y = [u[i] for i in fit_rows], y[fit_rows]
        self.char = self.ngt.CharacterLevelTransformer(a["max_len"], embedding_dim=a["char_dim"], case_insensitive=False)
        self.char_vocab, self.char_matrix = self.char.Fit()
        self.ngram = []
        for n in a["n"]:
            t = self.ngt.NBeddingTransformer(ngram_value=n, max_num_features=a["max_features"], max_document_length=a["max_len"],
                                             min_df=a["min_df"], max_df=a["max_df"], embedding_dim=a["embed_dim"],
                                             case_insensitive=False, weight_mode=self.ngt.WeightInitializer.randomly_initialize.value)
            r = t.Fit(u, y)
            self.ngram.append((t, r[2], r[3]))
        pickle.dump((self.char, self.char_vocab, self.char_matrix, self.ngram), open(d / "pre.pkl", "wb"))

    def load_pre(self, d):
        self.char, self.char_vocab, self.char_matrix, self.ngram = pickle.load(open(d / "pre.pkl", "rb"))

    def encode(self, urls):
        global _GRAMB
        _GRAMB = self
        u = list(urls)
        chunks = [u[i:i + 20000] for i in range(0, len(u), 20000)]
        parts = pool_map(_gramb_chunk, chunks) if len(chunks) > 1 else [_gramb_chunk(chunks[0])]
        return [np.concatenate([p[k] for p in parts]) for k in range(4)]

    def build(self):
        from tensorflow.keras.layers import Concatenate, Dense, Dropout
        a = self.a
        outs, ins = [], []
        specs = [(self.char_vocab, a["char_dim"], self.char_matrix)] + [(t[2], a["embed_dim"], t[1]) for t in self.ngram]
        for name, (vocab, dim, matrix) in zip(["embed_char", "embed_ngram_1", "embed_ngram_2", "embed_ngram_3"], specs):
            nm = self.mod.NBeddingModel(vocab_size=vocab, embedding_dim=dim, max_seq_length=a["max_len"], embedding_matrix=matrix,
                                        rnn_cell_size=a["rnn"], attention_width=a["attention_width"], warm_start=False)
            o, i = nm.CreateModel(embedding_layer_name=name)
            outs.append(o)
            ins.append(i)
        x = Dense(2 * a["rnn"], activation="relu", name="deep_features")(Concatenate()(outs))
        model = tf.keras.Model(inputs=ins, outputs=Dense(1, activation="sigmoid")(Dropout(0.2)(x)))
        model.compile(optimizer=tf.keras.optimizers.Adam(), loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def split(self, X, y, urls):
        """The authors' domain-stratified split: StratifiedGroupKFold(5, shuffle, seed 43), first fold."""
        from sklearn.model_selection import StratifiedGroupKFold
        a, b = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)
                    .split(np.zeros((len(y), 1)), y, groups=self.groups))
        rng = np.random.default_rng(43)
        a, b = np.asarray(a), np.asarray(b)
        rng.shuffle(a)
        rng.shuffle(b)
        return a, b

    def callbacks(self, checkpoint):
        return [tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min", save_best_only=True,
                                                   save_weights_only=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.85, patience=5, min_delta=1e-4, mode="min")]


def _gramb_chunk(urls):
    """The authors' transform; a URL shorter than n has no n-grams and receives the
    all-zero padded sequence for that channel."""
    g = _GRAMB
    out = [g.char.Transform(urls).astype("float32")]
    for t in g.ngram:
        ok = [i for i, s in enumerate(urls) if len(s) >= t[0].ngram_value]
        X = np.zeros((len(urls), g.a["max_len"]), dtype="float32")
        if ok:
            X[ok] = np.asarray(t[0].Transform([urls[i] for i in ok]), dtype="float32")
        out.append(X)
    return out


# ---------------------------------------------------------------------- BERT-PhishFinder
class BertPhishFinder:
    def __init__(self, cfg):
        d = common.third_party(cfg) / "bert"
        os.chdir(d)  # the authors' script refers to './distilbert-local'
        self.m = common.load_module("bert_phishfinder_train", d / "train_phishfinder.py")
        self.path = str(d / "distilbert-local")
        from transformers import DistilBertTokenizer
        self.tok = DistilBertTokenizer.from_pretrained(self.path)

    def fit_pre(self, urls, labels, d):
        pass

    def load_pre(self, d):
        pass

    def encode(self, urls):
        global _BPF
        _BPF = self
        u = list(urls)
        chunks = [u[i:i + 20000] for i in range(0, len(u), 20000)]
        parts = pool_map(_bpf_chunk, chunks) if len(chunks) > 1 else [_bpf_chunk(chunks[0])]
        return np.concatenate(parts)

    def build(self):
        from transformers import TFDistilBertModel
        return self.m.build_Bert_PhishFinder_model(TFDistilBertModel.from_pretrained(self.path))

    def split(self, X, y, urls):
        from sklearn.model_selection import train_test_split
        return train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)

    def callbacks(self, checkpoint):
        return [tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_accuracy", save_best_only=True,
                                                   save_weights_only=True),
                tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]


def _bpf_chunk(urls):
    return _BPF.m.bert_encode(urls, _BPF.tok).astype("int32")


MODELS = {"dephides": Dephides, "stealthphisher": StealthPhisher, "grambeddings": GramBeddings,
          "bert_phishfinder": BertPhishFinder}


def model_inputs(M, X):
    return M.inputs(X) if hasattr(M, "inputs") else X


def features(M, name, urls, which=None, rows=None):
    if name == "stealthphisher":
        return M.encode(M.feats(which, rows))
    return M.encode(urls)


# ---------------------------------------------------------------------- Stage A
def stage_a(cfg, name, smoke):
    d = common.output_dir(cfg, name) / "stage_a"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "complete.json").exists():
        return
    seed_all(cfg["baselines"]["seed"])
    M = MODELS[name](cfg)
    urls, y, _ = common.corpus(cfg, smoke)
    t_pre = time.monotonic()
    if name == "stealthphisher":
        M.fit_pre(M.feats("corpus"), y, d)
    elif name == "grambeddings":
        M.fit_pre(urls, y, d, fit_rows=np.random.RandomState(42).choice(len(urls), min(len(urls), 1_000_000), replace=False))
    else:
        M.fit_pre(urls, y, d)
    X = features(M, name, urls, "corpus")
    del urls
    gc.collect()
    preprocess_seconds = time.monotonic() - t_pre
    epochs, seconds = common.stage_a_budget(cfg, name)
    epochs = 1 if smoke else epochs
    model = M.build()
    cap = TimeCap(60.0 if smoke else seconds)
    callbacks, validation, initial = [cap, EpochSave(d)], None, 0
    if name == "bert_phishfinder":
        vu, vy = common.corpus_validation(cfg, smoke)
        validation = (model_inputs(M, features(M, name, vu)), vy)  # logged only; final weights are kept
    record = d / "epochs_done.json"
    if record.exists():
        initial = json.loads(record.read_text())["epochs"]
        model.load_weights(str(d / f"weights_epoch{initial}.h5"))
    history = model.fit(Batches(model_inputs(M, X), y, BATCH[name]), validation_data=validation, epochs=epochs,
                        initial_epoch=initial, verbose=2, callbacks=callbacks)
    model.save_weights(str(d / "weights.h5"))
    common.write_json(d / "complete.json", {"model": name, "corpus_rows": int(len(y)), "steps": cap.steps,
                                            "epochs": epochs, "time_cap_hit": cap.hit, "train_seconds": time.monotonic() - cap.t0,
                                            "preprocess_seconds": preprocess_seconds, "seed": cfg["baselines"]["seed"],
                                            "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
                                            "smoke": smoke})


# ---------------------------------------------------------------------- Stage B and scoring
def stage_b(cfg, name, arm, src, smoke):
    base = common.output_dir(cfg, name)
    out = base / f"{arm}_{src}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    seed_all(cfg["baselines"]["seed"])
    M = MODELS[name](cfg)
    urls, y, rows = common.source(cfg, src, smoke)
    if name == "grambeddings":
        M.groups = np.load(M.features / f"esld_{src}.npy", allow_pickle=True)[rows]
    raw = M.feats(src, rows) if name == "stealthphisher" else None
    tr, va = M.split(raw, y, urls)
    if arm == "equal_data":
        M.load_pre(base / "stage_a")
    elif name == "stealthphisher":
        M.fit_pre(raw[tr], y[tr], out)
    elif name == "dephides":
        M.fit_pre(urls, y, out)
    else:
        M.fit_pre([urls[i] for i in tr], y[tr], out)
    X = features(M, name, urls, src, rows)
    evaluations = [(set_name, frame, r, features(M, name, frame.url.to_numpy()[r].astype(str), set_name.replace("_test", ""), r))
                   for set_name, frame, r in common.evaluation_sets(cfg, src, smoke)]
    model = M.build()
    if arm == "equal_data":
        model.load_weights(str(base / "stage_a" / "weights.h5"))
    checkpoint = out / "best.h5"
    cap = TimeCap(120.0 if smoke else common.stage_b_seconds(cfg))
    history = model.fit(Batches(model_inputs(M, take(X, tr)), y[tr], BATCH[name]),
                        validation_data=(model_inputs(M, take(X, va)), y[va]),
                        epochs=1 if smoke else STAGE_B_EPOCHS[name], verbose=2, callbacks=M.callbacks(checkpoint) + [cap])
    used = "final"
    if checkpoint.exists():
        model.load_weights(str(checkpoint))
        used = "best_checkpoint"
    else:
        model.save_weights(str(out / "final.h5"))
    for set_name, frame, r, Xe in evaluations:
        common.save_scores(out, set_name, frame, r, model.predict(model_inputs(M, Xe), batch_size=512, verbose=0))
    common.write_json(out / "complete.json", {"model": name, "arm": arm, "source": src, "train_rows": int(len(tr)),
                                              "val_rows": int(len(va)), "epochs_run": len(history.history.get("loss", [])),
                                              "time_cap_hit": cap.hit, "weights_used": used,
                                              "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
                                              "smoke": smoke})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["stage_a", "stage_b"])
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--arm", choices=common.ARMS)
    ap.add_argument("--source")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the installation")
    a = ap.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    cfg = common.config(a.config)
    if a.step == "stage_a":
        stage_a(cfg, a.model, a.smoke)
    else:
        stage_b(cfg, a.model, a.arm, a.source, a.smoke)
