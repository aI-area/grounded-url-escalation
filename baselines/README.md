# Equal-data baselines

The proposed framework learns from a six-million-URL labelled corpus. To compare methods rather than data, every baseline is trained in two arms on exactly the same rows:

| Arm | Stage A | Stage B |
|---|---|---|
| `source_only` | none | the authors' recipe on the training and validation rows of one training source, from the authors' initial weights |
| `equal_data` | the baseline's own classifier trained on the corpus training split (shuffled, seed 42) with the authors' loss, optimiser, learning rate, batch size and sequence length; final weights | as above, starting from the Stage A weights |

Data-fitted preprocessing (tokenizers, n-gram vocabularies, feature selection, scalers) is fitted in Stage A and reused unchanged in Stage B of the equal-data arm.

Stage A budgets (`configs/default.yaml`, section `baselines`):

| Baseline | Stage A |
|---|---|
| BERT-PhishFinder, TransURL, PMANet | 3 passes over the corpus |
| DomURLs_BERT | 3 passes over the corpus (an 8-hour cap, about 2.5 passes, is set with `epochs: null, hours: 8`) |
| DEPHIDES, StealthPhisher, GramBeddings | the authors' epoch count, within 8 hours |

Stage B uses each author's validation split, epoch count and early-stopping or checkpoint rule, with a 6-hour wall-time cap for the models trained through `tf_models.py` and `torch_models.py`.

## Implementations

The wrappers import the model code of each baseline from `third_party/` (set `baselines.third_party` in the configuration). Obtain each implementation from the authors' release and place it as follows:

```
third_party/
  DomURLs_BERT/        data_utils/bertdataset.py, models/plm.py, module/pl_module.py, main_plm.py,
                       local_models/DomURLs_BERT/ (released checkpoint)
  transurl/            data_processing.py, Model_MMA.py
  pmanet/              data_processing.py, Model_PMA.py
  deephides/           train.py (build_cnn_complex, SEQUENCE_LENGTH, LEARNING_RATE, VAL_SPLIT)
  StealthPhisher/      train.py (perform_cspca, build_model), stealth_features.py
  gramsbedding/        NGramSequenceTransformer.py, Model.py
  bert/                train_phishfinder.py (bert_encode, build_Bert_PhishFinder_model), distilbert-local/
```

## Implementation notes

| Baseline | Note |
|---|---|
| All | Data come from the shared splits; the training and validation rows of a source feed the authors' own internal validation split. |
| TensorFlow models | Mini-batches are drawn by a `keras.utils.Sequence` with per-epoch shuffling, so that corpus-scale arrays never have to be materialised as a single tensor. |
| StealthPhisher | The 23 URL-string features of its extractor are used; the 5 page-content features require fetching the page and are not used, in keeping with the URL-only setting of the study. |
| GramBeddings | In Stage A the n-gram vocabulary is selected on a 1,000,000-URL random sample of the corpus. A URL shorter than *n* is encoded as the all-zero sequence in that n-gram channel. |
| TransURL, PMANet | The authors' training loop is used with a wall-time cap; validation accuracy uses p ≥ 0.5, which equals their argmax. Both models load `bert-base-uncased` through `pytorch_pretrained_bert`, as in their code. |
| TransURL, PMANet | The attention module is created inside `forward`, as in the published code; a fixed seed is set before scoring each evaluation set so that scores are reproducible. |

## Environments

| Scripts | Requirements |
|---|---|
| `domurls_bert.py`, `torch_models.py` | `requirements-torch.txt` (PyTorch, `transformers`, `pytorch-lightning`, `pytorch_pretrained_bert`) |
| `tf_models.py`, `prepare_features.py` | `requirements-tf.txt` (TensorFlow 2.10, `transformers`, `scikit-learn`, `joblib`) |

Run `scripts/prepare_data.py` in the main environment first so that every dataset and split is cached; the baseline environments then only read the cache.

## Running

```bash
PYTHON_TORCH=<torch-env>/bin/python PYTHON_TF=<tf-env>/bin/python \
    bash baselines/run_baselines.sh configs/default.yaml
python baselines/evaluate_baselines.py
```

Each step has a `--smoke` flag that trains on a few thousand rows to check an installation. Scores are written to `work_dir/baselines/<model>/<arm>_<source>/<set>.npz` with the dataset row ids, labels and positive-class probabilities. Every model scores the held-out test split of each training source (`<source>_test`, used for the development transfers and for calibration), the external test sets and the held-out set TE-6.

ExpertFusion, the eighth baseline in the paper, is compared through the per-URL predictions released with its own code.
