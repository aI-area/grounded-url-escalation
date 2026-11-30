# Reproducing the results of the paper

This guide maps every table and figure of the paper and its supplementary material to the command that produces it and to the values reported. All commands are run from the repository root after the model-development pipeline (`bash scripts/run_pipeline.sh`) and the baselines (`bash baselines/run_baselines.sh`) have completed. Result files are written to `outputs/results`.

Values are means over the 15 transfers (three training sources × five external test sets) unless stated otherwise, in percent. Small differences can arise from GPU non-determinism in training and from library versions.

## Main paper

### Main comparison

```bash
python scripts/evaluate.py
python baselines/evaluate_baselines.py
python analysis/paired_statistics.py --baselines outputs/results/baseline_cells.csv
```

| System | F1 | AP | AUC | FPR | R@1% | ΔF1 [95% CI] | p | Wins |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Proposed framework | 91.34 | 96.10 | 96.52 | 2.63 | 82.29 | | | |
| ExpertFusion¹ | 89.47 | 95.48 | 95.81 | 3.71 | 82.19 | 1.87 [0.81, 3.00] | 0.005 | 12/15 |
| DomURLs_BERT | 88.51 | 96.09 | 96.23 | 7.59 | 81.93 | 2.82 [1.33, 4.50] | 0.003 | 12/15 |
| BERT-PhishFinder | 87.10 | 93.55 | 95.13 | 8.15 | 71.43 | 4.24 [2.12, 6.63] | <0.001 | 14/15 |
| GramBeddings | 86.60 | 94.66 | 95.24 | 6.33 | 76.19 | 4.74 [3.03, 6.55] | <0.001 | 15/15 |
| PMANet | 86.10 | 93.70 | 94.90 | 7.99 | 70.98 | 5.24 [2.99, 7.78] | <0.001 | 15/15 |
| TransURL | 83.51 | 91.63 | 93.72 | 11.88 | 64.23 | 7.83 [4.63, 11.33] | <0.001 | 14/15 |
| DEPHIDES | 71.33 | 84.83 | 87.73 | 10.45 | 44.11 | 20.01 [15.73, 24.18] | <0.001 | 15/15 |
| StealthPhisher | 60.63 | 70.31 | 72.79 | 32.16 | 22.98 | 30.71 [26.62, 34.99] | <0.001 | 15/15 |

¹ Evaluated from the per-URL predictions released with its own code; add them with `--extra-cells` in `analysis/figures.py` and `analysis/tables.py`, and as an extra row of the baseline table for the paired statistics.

Every baseline is trained with the labelled corpus. Training on the source data alone (`source_only` arm in `baseline_cells.csv`) lowers each baseline by up to 19 F1 points and changes their ranking (`analysis/tables.py` → `corpus_effect.csv`).

### Ablation

```bash
python scripts/run_ablation.py
```

| Variant | F1 | AP | AUC | FPR | R@1% |
|---|---:|---:|---:|---:|---:|
| Full framework | 91.34 | 96.10 | 96.52 | 2.63 | 82.29 |
| LLM sees the URL only | 90.26 | 95.97 | 96.43 | 2.73 | 82.32 |
| URL-only LLM, averaged instead of stacked | 89.92 | 95.93 | 96.38 | 4.24 | 82.18 |
| URL-only LLM replaces the detector on escalated URLs | 89.74 | 89.37 | 93.39 | 4.34 | 62.77 |
| Without Stage III (detector only) | 88.93 | 95.58 | 96.10 | 6.15 | 81.40 |
| Fine-tuned classifier only | 87.71 | 95.29 | 95.79 | 6.34 | 80.79 |
| Gradient-boosted trees only | 88.06 | 95.26 | 96.03 | 3.80 | 78.18 |
| Corpus-memory vote only | 84.23 | 82.20 | 92.03 | 14.96 | 19.76 |
| Without corpus memory | 88.58 | 95.59 | 96.10 | 4.97 | 81.11 |
| Stage I: pre-trained encoder (tree readout) | 73.77 | 82.58 | 87.06 | 20.03 | 34.47 |
| Stage I: supervised fine-tuning (tree readout) | 84.22 ± 0.99 | 93.85 | 94.65 | 4.72 | 73.15 |
| Stage I: contrastive adaptation (tree readout) | 87.41 ± 0.51 | 94.95 | 95.81 | 4.05 | 76.42 |

Contrastive versus supervised adaptation: +3.19 F1 (95% CI [1.94, 4.54], p < 0.001, 13/15 transfers), +1.10 AP.

### Language model on escalated URLs and domains absent from the corpus

`scripts/evaluate.py` → `summary.json` and the `domain not in corpus` rows of `test_cells.csv`.

| | Value |
|---|---:|
| Escalated test URLs | 19.8% |
| LLM recall on escalated phishing URLs, URL only | 74.2 |
| LLM recall on escalated phishing URLs, with retrieved examples | 90.0 |
| Domains absent from the corpus: detector F1 / FPR | 86.05 / 6.22 |
| Domains absent from the corpus: URL-only LLM F1 / FPR | 87.12 / 3.29 |
| Domains absent from the corpus: full framework F1 / FPR | 87.70 / 3.06 |

### Retrieval geometry (figure: nearest-neighbour similarity)

```bash
python analysis/retrieval_geometry.py
```

| Escalated test URLs (111,601) | Adapted space | Pre-trained space |
|---|---:|---:|
| Median top-1 cosine similarity | 1.00 | 0.74 |
| Share with a neighbour at ≥ 0.99 | 70% | 0.2% |
| Share whose shown examples carry both labels | 16% | 60% |

### Error diagnosis (figure)

```bash
python analysis/error_diagnosis.py --system "Proposed=outputs/predictions/grounded/final/test/{source}__{target}.npz" \
    --system "Proposed, detector only=outputs/predictions/detector/final/test/{source}__{target}.npz" \
    --system "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{target}.npz"
```

Add one `--system` per baseline to obtain the full supplementary table.

### Inference cost

```bash
python analysis/latency.py
python scripts/sweep_gate_threshold.py
```

| System | ms / URL | URLs / s | F1 | FPR |
|---|---:|---:|---:|---:|
| DomURLs_BERT | 0.48 | 2,075 | 88.51 | 7.59 |
| Proposed, Stage II detector | 2.21 | 453 | 88.93 | 6.15 |
| Proposed, full (τ = 0.30, 14.7% escalated) | 44.2 | 23 | 90.96 | 3.29 |
| Proposed, full (τ = 0.40, 19.8% escalated) | 58.8 | 17 | 91.34 | 2.63 |

Measured on one NVIDIA RTX A6000 with 12 CPU threads over 10,000 test URLs.

### Figures

```bash
python analysis/figures.py [--extra-cells expertfusion_cells.csv]
```

Writes `cell_f1_heatmap.pdf`, `operating_points.pdf`, `retrieval_llm.pdf`, `error_diagnosis.pdf` and `robustness.pdf` to `results/figures`. The framework figure is `docs/framework.pdf`.

## Supplementary material

### Model selection on the development transfers

```bash
python scripts/select_design.py
```

| Design | F1 | AP | FPR | R@1% |
|---|---:|---:|---:|---:|
| Fine-tuned readout only | 88.40 | 96.00 | 10.00 | 74.85 |
| Fine-tuned + boosted trees | 89.95 | 97.20 | 7.67 | 80.88 |
| Fine-tuned + corpus memory | 84.59 | 97.18 | 19.41 | 76.75 |
| **Fine-tuned + boosted trees + corpus memory** (selected) | 90.03 | 97.51 | 9.73 | 81.58 |
| URL-only LLM, averaging | 91.88 | 97.90 | 6.70 | 82.42 |
| URL-only LLM, logistic stacking | 93.07 | 97.98 | 4.11 | 82.37 |
| **Retrieval-grounded LLM, logistic stacking** (selected) | 94.15 | 98.23 | 4.28 | 82.78 |

### Robustness to URL perturbations

```bash
python analysis/robustness.py
```

| Perturbation | Detector F1 | Detector FPR | Detector attack | Full F1 | Full FPR | Full attack |
|---|---:|---:|---:|---:|---:|---:|
| None | 92.95 | 5.77 | – | 94.20 | 1.57 | – |
| Scheme change | 83.08 | 27.87 | 3.05 | 87.70 | 16.83 | 1.80 |
| Trailing slash | 93.57 | 4.90 | 1.48 | 94.34 | 1.80 | 0.96 |
| Benign query parameter | 88.82 | 4.33 | 10.33 | 90.18 | 1.60 | 8.52 |
| Extra path depth | 88.51 | 15.83 | 2.86 | 91.62 | 7.60 | 2.54 |
| Percent encoding | 90.27 | 8.47 | 4.70 | 91.39 | 6.60 | 3.09 |
| Hyphenated or prefixed subdomain | 74.13 | 65.17 | 0.51 | 80.51 | 43.47 | 0.18 |
| Delimiter noise | 92.94 | 5.13 | 2.31 | 93.67 | 2.47 | 1.69 |
| Three combined at random | 76.43 | 47.30 | 5.67 | 79.22 | 39.77 | 4.24 |
| Brand insertion | 85.92 | 25.10 | 0.68 | 88.45 | 18.37 | 0.44 |

### Temporal check of the language model's knowledge

Download the PhishTank `online-valid.csv.gz` export and the Tranco `top-1m.csv.zip` list, then:

```bash
python analysis/dated_cohort.py build --phishtank <path>/online-valid.csv.gz --tranco <path>/top-1m.csv.zip
python analysis/dated_cohort.py flags
python analysis/dated_cohort.py score
python baselines/domurls_bert.py score --input outputs/cohort/cohort.csv --output outputs/cohort/domurls_bert.npz
python analysis/dated_cohort.py analyze --baseline DomURLs_BERT=outputs/cohort/domurls_bert.npz
```

Grounded LLM recall on escalated phishing URLs: PRE 89.7, GAP 85.8, POST 89.1. The cohort composition depends on the date of the PhishTank export.

### Escalation threshold

```bash
python scripts/sweep_gate_threshold.py
```

| LLM input | τ | F1 | AP | AUC | FPR | R@1% | Escalated |
|---|---:|---:|---:|---:|---:|---:|---:|
| – (detector only) | 0 | 88.93 | 95.58 | 96.10 | 6.15 | 81.40 | 0.0% |
| URL only | 0.10 | 89.62 | 95.59 | 96.10 | 5.14 | 81.65 | 3.7% |
| URL only | 0.20 | 90.04 | 95.74 | 96.23 | 4.24 | 82.02 | 10.7% |
| URL only | 0.30 | 90.31 | 95.86 | 96.33 | 3.39 | 82.32 | 14.7% |
| URL only | 0.40 | 90.26 | 95.97 | 96.43 | 2.73 | 82.32 | 19.8% |
| URL + retrieved examples | 0.30 | 90.96 | 95.95 | 96.40 | 3.29 | 82.31 | 14.7% |
| URL + retrieved examples | 0.40 | 91.34 | 96.10 | 96.52 | 2.63 | 82.29 | 19.8% |

### Learned retrieval-attention head

```bash
python analysis/retrieval_attention_head.py neighbours
python analysis/retrieval_attention_head.py train --source TR-1   # and TR-2, TR-3
python analysis/retrieval_attention_head.py evaluate
```

| Detector | Dev F1 | Dev AP | Test F1 | Test AP | Test FPR |
|---|---:|---:|---:|---:|---:|
| **Fine-tuned + boosted trees + memory vote** (selected) | 90.03 | 97.51 | 88.93 | 95.58 | 6.15 |
| Retrieval head only | 89.84 | 96.77 | 87.41 | 94.42 | 5.19 |
| Fine-tuned + retrieval head | 89.52 | 97.04 | 88.49 | 95.38 | 5.52 |
| Fine-tuned + boosted trees + retrieval head | 90.34 | 97.33 | 88.57 | 95.54 | 4.70 |

### Per-transfer tables

```bash
python analysis/tables.py [--extra-cells expertfusion_cells.csv]
```

Writes per-transfer F1, AP, ROC AUC, FPR and R@1% tables for every system, and the effect of the corpus on each baseline, as CSV and LaTeX to `results/tables`.
