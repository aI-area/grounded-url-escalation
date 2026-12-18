# When the URL Is Not Enough

Code for the paper *When the URL Is Not Enough: Knowledge-Grounded Large Language Model Escalation for Phishing URL Detection under Distribution Shift*.

Phishing URL detectors that score highly within one benchmark lose much of their accuracy on data from another source. The framework treats the two causes of this gap separately:

![Framework overview](docs/framework.png)

| Stage | Component | Role |
|---|---|---|
| I | Pairwise adaptation | A compact sentence encoder (all-MiniLM-L12-v2) is adapted to URLs by regressing the cosine similarity of same-class and cross-class URL pairs from a six-million-URL labelled corpus. |
| II | Detector | The adapted encoder is read out three ways: fine-tuned end to end, as a frozen embedding for gradient-boosted trees, and as the metric space of a labelled corpus memory. The three scores are averaged. |
| III | Knowledge escalation | URLs on which the detector is uncertain (about one in five) are sent to a locally served large language model together with the most similar labelled corpus URLs, retrieved in the pre-trained encoder space. Logistic stacking fuses the two judgements. |

Evidence is retrieved in the pre-trained space. Adaptation concentrates each class in a narrow region (the nearest corpus URLs of a query reach a median cosine similarity of 0.998 after adaptation, against 0.745 before), so near neighbours in the adapted space reflect the class rather than the surface form of the URL.

## Results

Mean over the 15 transfers from three training sources to five external test sets. Every baseline is trained with the same labelled corpus (see `baselines/`).

| System | F1 | AP | AUC | FPR | R@1% FPR |
|---|---:|---:|---:|---:|---:|
| Proposed framework | 91.23 | 96.09 | 96.50 | 2.60 | 82.16 |
| Proposed, URL-only language model | 90.06 | 95.94 | 96.41 | 2.78 | 81.72 |
| Proposed, detector only | 88.93 | 95.58 | 96.10 | 6.15 | 81.40 |
| DomURLs_BERT (strongest transformer baseline) | 88.40 | 95.88 | 96.01 | 7.63 | 80.73 |

All values are percentages. With retrieved evidence the language model recognises 90.0% of the phishing URLs that the detector finds uncertain, against 74.2% when it sees the URL alone.

On TE-6, a further test set of 105,154 URLs collected in 2025 and 2026 and scored once with all settings fixed, the framework reaches F1 90.24, AP 97.58 and FPR 1.50 (mean over the three training sources); see `docs/REPRODUCTION.md` for all systems.

## Repository layout

```
configs/default.yaml        all settings and the data/output locations
src/grounded_escalation/    the method as an installable package
  data.py                   loading, URL normalisation, domain-disjoint splits, development rows,
                            removal of known URLs from the calibration rows, held-out rows
  encoder.py                Stage I: pairwise adaptation of the encoder (and the supervised variant)
  readouts.py               Stage II: fine-tuned readout and gradient-boosted trees
  memory.py                 corpus memory: readout 3 and evidence retrieval
  detector.py               detector score and uncertainty gate
  evidence.py               Stage III: uncertainty gate and evidence retrieval
  knowledge.py              Stage III: prompts and language model scoring
  stacking.py               logistic stacking and Platt calibration with class-restoring weights
  evaluation.py             per-transfer assembly of scores and stacker fitting
  framework.py              end-to-end scoring of arbitrary URLs
  metrics.py                metrics, paired statistics, Holm correction, bootstraps over targets
  predictions.py            loading scores of other systems for the analyses
  perturbations.py          URL perturbations for the robustness analysis
scripts/                    model development and evaluation steps, run_pipeline.sh, predict.py
analysis/                   statistics, controls, sensitivity, attacks, held-out test, figures, tables
baselines/                  equal-data training and scoring of the baselines
data/                       data description and expected layout
docs/                       framework figure and the reproduction guide
tests/                      unit tests (CPU only)
```

`docs/REPRODUCTION.md` maps every table and figure of the paper and its supplementary material to the command that produces it and to the values reported.

## Installation

Python 3.10 or later and a CUDA GPU are required. All experiments in the paper ran on NVIDIA RTX A6000 GPUs (48 GB); the language model (Qwen2.5-32B-Instruct with 4-bit AWQ weights) is served by vLLM on one such GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The baselines run in their own environments; see `baselines/README.md`.

## Data

The three training sources, the five external test sets and the held-out test set TE-6 are included in `data/`, exactly as used in the experiments. Only the labelled corpus must be downloaded (see `data/README.md`):

```
data/
  corpus/corpus.csv                         download separately
  sources/TR-1.csv.gz  TR-2.csv.gz  TR-3.csv.gz
  targets/TE-1.csv.gz  TE-2.csv.gz  TE-3.csv.gz  TE-4.csv.gz  TE-5.csv.gz
  held_out/TE-6.csv.gz
```

Intermediate files (embeddings, checkpoints, predictions, about 60 GB) are written to `outputs/`; both locations can be changed in `configs/default.yaml`.

## Model development

`bash scripts/run_pipeline.sh configs/default.yaml` runs every step below in order. Each step writes below `work_dir` and skips work that is already complete.

| Step | Script | What it does |
|---|---|---|
| Data | `prepare_data.py` | cleans the corpus, splits each training source 80/10/10 by registered domain, builds the development rows |
| Stage I | `train_encoder.py --seed 42` (43, 44) | pairwise adaptation of all-MiniLM-L12-v2 on the corpus: cosine regression on same-class and cross-class URL pairs, 3 epochs, batch 256, learning rate 2e-5 |
| Stage I | `encode_datasets.py --encoder seed42` (seed43, seed44, pretrained) | embeds every source and test set with the adapted and the pre-trained encoders |
| Stage II | `train_readouts.py --readout finetune --seed 42 --source TR-1` | readout 1: end-to-end fine-tuning of the adapted encoder with a linear head, best validation log-loss |
| Stage II | `train_readouts.py --readout trees --seed 42 --source TR-1` | readout 2: gradient-boosted trees on the frozen adapted embedding, early stopping |
| Stage II | `build_corpus_memory.py` | readout 3: similarity-weighted vote over the 32 nearest corpus URLs; also builds the pre-trained index used for evidence |
| Stage III | `retrieve_evidence.py --split dev` (test) | gate: escalates URLs with \|p_det - 0.5\| < 0.40 and retrieves 8 labelled corpus URLs in the pre-trained space |
| Stage III | `score_with_llm.py --split dev --mode grounded` (url_only) | first-token P(Yes \| Yes or No) from Qwen2.5-32B-Instruct-AWQ |
| Selection | `select_design.py` | readout combination, fusion rule and LLM input chosen on the development transfers |
| Fusion | `evaluate.py` | logistic stacking fitted on the development transfers (known URLs removed, see below), evaluation on the 15 test transfers |
| Cost | `sweep_gate_threshold.py` | results for gate thresholds 0.10 to 0.40 |
| Ablation | `run_ablation.py` | Stage III variants, Stage II readout subsets, Stage I encoder comparison |

Readouts 1 and 2 are trained for every Stage I seed (42, 43, 44) and training source (TR-1, TR-2, TR-3) and averaged over seeds. The Stage I rows of the ablation additionally need a supervised encoder per seed (`train_encoder.py --objective supervised`) and tree readouts on the supervised and pre-trained encoders (`train_readouts.py --readout trees --encoder-family supervised|pretrained`); `run_pipeline.sh` includes them.

Protocol:

- No registered domain is shared between the training, validation and test rows of a source.
- Every design choice and the stacking coefficients are fitted on the six development transfers (the test split of one training source scored by a model trained on another, with exact URL overlaps removed). The external test sets are used for evaluation only.
- Before the stacking function is fitted, development URLs that occur in the training split of the corpus or anywhere in the training source (ignoring the scheme, a leading `www.` and a final slash) are removed, because the retrieved evidence would contain their own label. The remaining escalated URLs are weighted so that each class keeps its share from before the removal, and each development transfer receives the same total weight (`stacking.exclude_known_urls` in the configuration; `evaluate.py --all-development-rows` fits on all rows for comparison).
- TE-6 was scored once, after every setting had been fixed. Its primary rows exclude URLs that occur in the corpus, the training sources or TE-1 to TE-5, and repeated URLs.

## Results files and analyses

`scripts/evaluate.py` writes `results/test_cells.csv` (per-transfer metrics of the framework, the URL-only variant and the detector alone, for all URLs and for URLs whose domain is absent from the corpus) and `results/summary.json` (means, language model accuracy on escalated URLs, stacker coefficients).

| Result | Script |
|---|---|
| Baseline table (both arms) | `baselines/evaluate_baselines.py` |
| Paired comparison: bootstrap CI over transfers and over targets, Wilcoxon test with Holm correction, wins | `analysis/paired_statistics.py --baselines outputs/results/baseline_cells.csv` |
| Overlap of every dataset with the corpus; surface cues and domain concentration | `analysis/dataset_overlap.py` |
| Calibration without a language model (detector and baselines) | `analysis/calibration_without_llm.py` |
| Stage III attached to a baseline detector | `analysis/escalate_baseline.py --baseline NAME=TEMPLATE` |
| Sensitivity of Stage III: number of examples, prompt, label controls, other language models | `analysis/llm_sensitivity.py prompts / score / evaluate` |
| Prompt injection and corpus poisoning | `analysis/attacks.py` |
| Results by coverage of the registered domain; at most ten URLs per domain | `analysis/domain_views.py` |
| Simple reference models (character TF-IDF, nearest neighbours, host look-up) | `analysis/simple_references.py tfidf / lookup / knn / evaluate` |
| Similarity structure of the embedding space during Stage I | `analysis/similarity_by_epoch.py train / measure` |
| Held-out test on TE-6 | `analysis/held_out.py score / evaluate` |
| Nearest-neighbour similarity in the adapted and pre-trained spaces | `analysis/retrieval_geometry.py` |
| Error diagnosis by URL shape and domain exposure | `analysis/error_diagnosis.py --system NAME=TEMPLATE ...` |
| Robustness to URL perturbations | `analysis/robustness.py` |
| Inference cost (batches and single URLs) | `analysis/latency.py [--single]` |
| Temporal check on a dated cohort | `analysis/dated_cohort.py build / flags / score / analyze` |
| Learned retrieval-attention head | `analysis/retrieval_attention_head.py neighbours / train / evaluate` |
| Figures | `analysis/figures.py` |
| Per-transfer tables and effect of the corpus on each baseline | `analysis/tables.py` |

Example for the error diagnosis:

```bash
python analysis/error_diagnosis.py \
    --system "Proposed=outputs/predictions/grounded/final/test/{source}__{target}.npz" \
    --system "Proposed, detector only=outputs/predictions/detector/final/test/{source}__{target}.npz" \
    --system "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{target}.npz"
```

## Scoring new URLs

```bash
python scripts/predict.py --source TR-2 --input urls.txt --output scores.csv
```

The output contains the detector probability, whether the URL was escalated, the language model score and the final probability.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

```bibtex
@article{hussain_url_not_enough,
  title   = {When the {URL} Is Not Enough: Knowledge-Grounded Large Language Model Escalation for Phishing {URL} Detection under Distribution Shift},
  author  = {Hussain, Musarat and Hussain, Jamil and Abbas, Junaid and Afzal, Muhammad and Tsang, Kim-Fung and Guo, Jingjing and Wu, Hongyan},
  journal = {Knowledge-Based Systems}
}
```

Citation metadata is also provided in `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep the licences of their original sources; see `data/README.md`.
