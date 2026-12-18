# Reproducing the results of the paper

This guide maps every table and figure of the paper and its supplementary material to the command that produces it and to the values reported. All commands are run from the repository root after the model-development pipeline (`bash scripts/run_pipeline.sh`) and the baselines (`bash baselines/run_baselines.sh`) have completed. Result files are written to `outputs/results`.

Values are means over the 15 transfers (three training sources × five external test sets) unless stated otherwise, in percent. Small differences can arise from GPU non-determinism in training and from library versions.

Baseline scores are passed to the analyses as path templates, `NAME=TEMPLATE`, with the placeholders `{source}` and `{set}` (the scored dataset; `<source>_test` for development transfers), for example

```
DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz
```

## Main paper

### Overlap of the datasets with the corpus

```bash
python analysis/dataset_overlap.py
```

| Dataset | URL | Host | Domain | Near neighbour (≥ 0.95) |
|---|---:|---:|---:|---:|
| TR-1 | 39.94 | 69.1 | 81.3 | – |
| TR-2 | 1.17 | 7.6 | 23.2 | – |
| TR-3 | 85.68 | 91.3 | 96.4 | – |
| TE-1 | 0.48 | 28.1 | 56.0 | 3.5 |
| TE-2 | 0.03 | 38.1 | 71.3 | 6.7 |
| TE-3 | 0.48 | 15.2 | 48.9 | 7.6 |
| TE-4 | 0.64 | 20.6 | 38.6 | 6.2 |
| TE-5 | 2.89 | 29.8 | 44.0 | 6.4 |
| TE-6 | 0.00 | 33.3 | 57.0 | – |

Share of each dataset that occurs in the training split of the corpus. URL: same URL after removing the scheme, a leading `www.` and a final slash. TE-6 counts its primary rows.

### Main comparison

```bash
python scripts/evaluate.py
python baselines/evaluate_baselines.py
python analysis/paired_statistics.py --baselines outputs/results/baseline_cells.csv \
    --predictions "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
```

| System | F1 | AP | AUC | FPR | R@1% | ΔF1 [95% CI, transfers] | [95% CI, targets] | p (Holm) | Wins |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Proposed framework | 91.23 | 96.09 | 96.50 | 2.60 | 82.16 | | | | |
| ExpertFusion¹ | 89.47 | 95.48 | 95.81 | 3.71 | 82.19 | 1.76 [0.65, 2.96] | [0.51, 3.72] | 0.015 | 12/15 |
| DomURLs_BERT | 88.40 | 95.88 | 96.01 | 7.63 | 80.73 | 2.83 [1.37, 4.43] | [0.96, 4.97] | 0.007 | 13/15 |
| BERT-PhishFinder | 87.10 | 93.55 | 95.13 | 8.15 | 71.43 | 4.13 [1.97, 6.53] | [1.38, 6.88] | 0.003 | 13/15 |
| GramBeddings | 86.60 | 94.66 | 95.24 | 6.33 | 76.19 | 4.63 [2.92, 6.49] | [2.54, 6.96] | <0.001 | 15/15 |
| PMANet | 86.10 | 93.70 | 94.90 | 7.99 | 70.98 | 5.13 [2.82, 7.69] | [2.25, 8.01] | <0.001 | 15/15 |
| TransURL | 83.51 | 91.63 | 93.72 | 11.88 | 64.23 | 7.72 [4.44, 11.20] | [3.17, 12.62] | <0.001 | 14/15 |
| DEPHIDES | 71.33 | 84.83 | 87.73 | 10.45 | 44.11 | 19.90 [15.75, 24.17] | [12.99, 26.44] | <0.001 | 15/15 |
| StealthPhisher | 60.63 | 70.31 | 72.79 | 32.16 | 22.98 | 30.60 [26.59, 34.81] | [26.81, 36.93] | <0.001 | 15/15 |

¹ Evaluated from the per-URL predictions released with its own code; add them with `--extra-cells` in `analysis/paired_statistics.py`, `analysis/figures.py` and `analysis/tables.py`.

The interval over targets resamples the five test sets and averages over sources. `--predictions` adds a two-level interval (URLs within each test set, then test sets), and the p-values are Holm-adjusted within each metric. Every baseline is trained with the labelled corpus. DomURLs_BERT runs three full passes of its corpus stage. Training on the source data alone (`source_only` arm in `baseline_cells.csv`) lowers each baseline by up to 19 F1 points and changes their ranking (`analysis/tables.py` → `corpus_effect.csv`).

### Ablation

```bash
python scripts/run_ablation.py
python analysis/calibration_without_llm.py
```

| Variant | F1 | AP | AUC | FPR | R@1% |
|---|---:|---:|---:|---:|---:|
| Full framework | 91.23 | 96.09 | 96.50 | 2.60 | 82.16 |
| LLM sees the URL only | 90.06 | 95.94 | 96.41 | 2.78 | 81.72 |
| URL-only LLM, averaged instead of stacked | 89.92 | 95.93 | 96.38 | 4.24 | 82.18 |
| URL-only LLM replaces the detector on escalated URLs | 89.74 | 89.37 | 93.39 | 4.34 | 62.77 |
| Calibrated detector, no LLM | 86.40 | 95.58 | 96.09 | 2.12 | 81.40 |
| Without Stage III (detector only) | 88.93 | 95.58 | 96.10 | 6.15 | 81.40 |
| Fine-tuned classifier only | 87.71 | 95.29 | 95.79 | 6.34 | 80.79 |
| Gradient-boosted trees only | 88.06 | 95.26 | 96.03 | 3.80 | 78.18 |
| Corpus-memory vote only | 84.23 | 82.20 | 92.03 | 14.96 | 19.76 |
| Without corpus memory | 88.58 | 95.59 | 96.10 | 4.97 | 81.11 |
| Stage I: pre-trained encoder (tree readout) | 73.77 | 82.58 | 87.06 | 20.03 | 34.47 |
| Stage I: supervised fine-tuning (tree readout) | 84.22 ± 0.99 | 93.85 | 94.65 | 4.72 | 73.15 |
| Stage I: pairwise adaptation (tree readout) | 87.41 ± 0.51 | 94.95 | 95.81 | 4.05 | 76.42 |

Pairwise adaptation versus supervised fine-tuning: +3.19 F1 (95% CI [1.94, 4.54], p < 0.001, 13/15 transfers). Full framework versus the calibrated detector: +4.83 F1 (95% CI [3.19, 6.96], 14/15 transfers).

### Calibration without a language model and Stage III on other detectors

```bash
python analysis/calibration_without_llm.py --baseline "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
python scripts/retrieve_evidence.py --split dev  --detector "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
python scripts/retrieve_evidence.py --split test --detector "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
python scripts/score_with_llm.py --split dev  --mode grounded --prompts DomURLs_BERT    # and --mode url_only
python scripts/score_with_llm.py --split test --mode grounded --prompts DomURLs_BERT    # and --mode url_only
python analysis/escalate_baseline.py --baseline "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
```

| Variant | F1 | AP | AUC | FPR | R@1% |
|---|---:|---:|---:|---:|---:|
| Proposed detector, threshold 0.5 | 88.93 | 95.58 | 96.10 | 6.15 | 81.40 |
| Proposed detector, calibrated, no LLM | 86.40 | 95.58 | 96.09 | 2.12 | 81.40 |
| Proposed detector + Stage III, URL-only LLM | 90.06 | 95.94 | 96.41 | 2.78 | 81.72 |
| Proposed detector + Stage III, grounded LLM (full framework) | 91.23 | 96.09 | 96.50 | 2.60 | 82.16 |
| DomURLs_BERT, threshold 0.5 | 88.40 | 95.88 | 96.01 | 7.63 | 80.73 |
| DomURLs_BERT, calibrated, no LLM | 87.97 | 95.88 | 96.01 | 3.94 | 80.73 |
| DomURLs_BERT + Stage III, URL-only LLM | 89.65 | 95.96 | 96.08 | 4.68 | 80.91 |
| DomURLs_BERT + Stage III, grounded LLM | 90.59 | 96.03 | 96.16 | 4.45 | 81.33 |
| ExpertFusion, threshold 0.5 | 89.47 | 95.48 | 95.81 | 3.71 | 82.19 |
| ExpertFusion, calibrated, no LLM | 85.32 | 95.48 | 95.81 | 1.58 | 82.19 |

Calibrated: Platt scaling of the uncertain URLs (|p − 0.5| < 0.40), fitted on the development transfers with the same weights as the stacking function.

### Sensitivity of Stage III

```bash
python analysis/llm_sensitivity.py prompts
python analysis/llm_sensitivity.py score --tag qwen32b
python analysis/llm_sensitivity.py score --tag qwen7b --model Qwen/Qwen2.5-7B-Instruct --arms K8 url_only
python analysis/llm_sensitivity.py score --tag mistral24b --model <Mistral-Small-24B-Instruct AWQ checkpoint> \
    --quantization awq --token-ids --fix-mistral-regex --arms K8 url_only
python analysis/llm_sensitivity.py evaluate
```

25% sample of every test set; every row refits its own stacking function on its development answers.

| Variant | F1 | AP | FPR | ΔF1 [95% CI] | p |
|---|---:|---:|---:|---|---:|
| Reference: Qwen2.5-32B, K = 8 | 91.05 | 95.96 | 2.80 | | |
| K = 0 (URL only) | 89.91 | 95.82 | 2.91 | −1.14 [−1.57, −0.72] | <0.001 |
| K = 2 | 90.98 | 95.94 | 2.78 | −0.07 [−0.17, 0.02] | 0.19 |
| K = 4 | 91.06 | 95.95 | 2.77 | 0.01 [−0.08, 0.10] | 0.49 |
| K = 16 | 91.19 | 95.99 | 2.72 | 0.14 [0.04, 0.26] | 0.010 |
| Alternative prompt | 90.68 | 95.88 | 2.66 | −0.37 [−0.60, −0.15] | 0.008 |
| Without similarity scores | 91.05 | 95.97 | 2.84 | 0.00 [−0.06, 0.05] | 0.52 |
| Labels permuted within each list | 90.48 | 95.84 | 2.76 | −0.57 [−0.83, −0.30] | 0.002 |
| Labels permuted across prompts | 88.34 | 95.61 | 2.65 | −2.71 [−3.99, −1.72] | <0.001 |
| Vote of the eight examples, no LLM | 87.16 | 95.48 | 2.68 | −3.89 [−5.53, −2.29] | 0.001 |
| Mistral-Small-24B, URL only | 89.70 | 95.80 | 2.90 | −1.35 [−1.99, −0.73] | 0.001 |
| Mistral-Small-24B, K = 8 | 91.08 | 96.05 | 2.81 | 0.04 [−0.14, 0.20] | 0.68 |
| Qwen2.5-7B, URL only | 88.74 | 95.72 | 3.26 | −2.31 [−3.78, −1.12] | <0.001 |
| Qwen2.5-7B, K = 8 | 89.94 | 95.88 | 2.44 | −1.11 [−2.26, −0.06] | 0.095 |

### Held-out test on TE-6

```bash
python analysis/held_out.py score
python analysis/held_out.py score --http
python analysis/held_out.py evaluate --system "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
```

The baselines score TE-6 together with the other test sets (`baselines/run_baselines.sh`). Primary rows (105,154 URLs, 41,562 phishing), mean over the three training sources; Δ: framework minus row, 95% CI from 2,000 bootstrap samples of registered domains.

| System | F1 | AP | AUC | FPR | R@1% | ΔF1 [95% CI] | ΔFPR [95% CI] |
|---|---:|---:|---:|---:|---:|---|---|
| Proposed framework | 90.24 | 97.58 | 98.16 | 1.50 | 76.26 | | |
| LLM sees the URL only | 91.13 | 97.41 | 97.97 | 1.42 | 77.76 | −0.89 [−1.55, −0.26] | 0.08 [−0.16, 0.40] |
| Detector only | 89.90 | 96.31 | 97.09 | 4.26 | 75.21 | 0.34 [−3.46, 3.62] | −2.76 [−4.82, −1.38] |
| DomURLs_BERT | 90.75 | 98.08 | 98.61 | 2.82 | 81.65 | −0.51 [−1.66, 0.86] | −1.32 [−2.61, −0.36] |
| BERT-PhishFinder | 88.55 | 95.35 | 97.14 | 5.59 | 50.09 | 1.69 [−1.79, 5.68] | −4.09 [−7.40, −1.92] |
| ExpertFusion | 87.37 | 97.05 | 98.01 | 2.33 | 71.40 | 2.88 [1.59, 3.94] | −0.84 [−1.07, −0.61] |
| GramBeddings | 86.46 | 96.14 | 97.33 | 3.07 | 66.14 | 3.78 [−0.11, 6.60] | −1.57 [−1.80, −1.33] |
| TransURL | 83.41 | 92.83 | 95.57 | 6.85 | 46.78 | 6.83 [4.31, 9.77] | −5.35 [−7.70, −3.76] |
| PMANet | 82.33 | 91.86 | 95.05 | 5.95 | 41.84 | 7.91 [5.49, 11.03] | −4.46 [−7.71, −2.35] |
| DEPHIDES | 58.09 | 70.56 | 80.33 | 18.07 | 12.16 | 32.16 [27.67, 36.48] | −16.58 [−19.28, −13.79] |
| StealthPhisher | 48.10 | 51.56 | 62.08 | 30.59 | 2.88 | 42.14 [38.74, 45.18] | −29.10 [−32.38, −25.69] |

### Language model on escalated URLs and domains absent from the corpus

`scripts/evaluate.py` → `summary.json`; `analysis/domain_views.py` → `domain_coverage_cells.csv`.

| | Value |
|---|---:|
| Escalated test URLs | 19.8% |
| LLM recall on escalated phishing URLs, URL only | 74.2 |
| LLM recall on escalated phishing URLs, with retrieved examples | 90.0 |
| Domains absent from the corpus: detector F1 | 86.05 |
| Domains absent from the corpus: URL-only LLM F1 / FPR | 87.14 / 3.37 |
| Domains absent from the corpus: full framework F1 / FPR | 87.60 / 2.97 |
| Domains present in the corpus: URL-only LLM F1 / full framework F1 | 90.67 / 91.94 |

### Retrieval geometry (figure: nearest-neighbour similarity)

```bash
python analysis/retrieval_geometry.py
```

| Escalated test URLs (111,601) | Adapted space | Pre-trained space |
|---|---:|---:|
| Median top-1 cosine similarity | 1.00 | 0.74 |
| Share with a neighbour at ≥ 0.99 | 70% | 0.2% |
| Share whose shown examples carry both labels | 16% | 60% |

### Embedding space during Stage I

```bash
python analysis/similarity_by_epoch.py train      # seed 42 again, saving the encoder four times per epoch
python analysis/similarity_by_epoch.py measure
```

| Epoch | Within phishing | Within legitimate | Between | Median top-1 | ≥ 0.99 | Mixed labels |
|---|---:|---:|---:|---:|---:|---:|
| 0 (pre-trained) | 0.266 | 0.222 | 0.208 | 0.745 | 0.2% | 60.1% |
| 0.25 | 0.947 | 0.944 | 0.054 | | | |
| 0.5 | 0.945 | 0.959 | 0.047 | | | |
| 1 | 0.951 | 0.960 | 0.045 | 0.997 | 61.3% | 19.8% |
| 2 | 0.957 | 0.959 | 0.039 | 0.997 | 62.0% | 17.8% |
| 3 | 0.960 | 0.960 | 0.039 | 0.998 | 66.9% | 15.8% |
| Encoder used in the paper | 0.961 | 0.960 | 0.039 | 0.998 | 66.5% | 15.7% |

Mean cosine similarity of 10,000 phishing and 10,000 legitimate corpus URLs from domains not seen in training; nearest-neighbour statistics of 10,000 escalated test URLs.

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
| DomURLs_BERT | 0.48 | 2,075 | 88.40 | 7.63 |
| Proposed, Stage II detector | 2.21 | 453 | 88.93 | 6.15 |
| Proposed, full (τ = 0.30, 14.7% escalated) | 44.2 | 23 | 91.04 | 3.30 |
| Proposed, full (τ = 0.40, 19.8% escalated) | 58.8 | 17 | 91.23 | 2.60 |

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
python scripts/select_design.py --exclude-known-urls
```

| Design | F1 | AP | FPR | R@1% | F1, cleaned | AP, cleaned | FPR, cleaned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine-tuned readout only | 88.40 | 96.00 | 10.00 | 74.85 | 86.57 | 96.12 | 12.71 |
| Fine-tuned + boosted trees | 89.95 | 97.20 | 7.67 | 80.88 | 88.01 | 96.95 | 10.08 |
| Fine-tuned + corpus memory | 84.59 | 97.18 | 19.41 | 76.75 | 81.68 | 97.01 | 21.62 |
| **Fine-tuned + boosted trees + corpus memory** (selected) | 90.03 | 97.51 | 9.73 | 81.58 | 86.86 | 97.14 | 12.96 |
| URL-only LLM, averaging | 91.88 | 97.90 | 6.69 | 82.42 | 91.43 | 97.65 | 7.49 |
| URL-only LLM, logistic stacking | 93.07 | 97.98 | 4.11 | 82.36 | 92.97 | 97.70 | 4.92 |
| **Retrieval-grounded LLM, logistic stacking** (selected) | 94.15 | 98.23 | 4.28 | 82.78 | 92.08 | 97.74 | 5.63 |

Cleaned: only development URLs that occur neither in the corpus nor in the training source, weighted to the class shares of each transfer; one development transfer keeps no URL and is left out.

### Robustness to URL perturbations

```bash
python analysis/robustness.py
```

| Perturbation | Detector F1 | Detector FPR | Detector attack | Full F1 | Full FPR | Full attack |
|---|---:|---:|---:|---:|---:|---:|
| None | 92.95 | 5.77 | – | 94.00 | 1.53 | – |
| Scheme change | 83.08 | 27.87 | 3.05 | 87.46 | 16.57 | 2.41 |
| Trailing slash | 93.57 | 4.90 | 1.48 | 94.12 | 1.73 | 1.29 |
| Benign query parameter | 88.82 | 4.33 | 10.33 | 89.97 | 1.50 | 8.85 |
| Extra path depth | 88.51 | 15.83 | 2.86 | 91.43 | 7.63 | 2.85 |
| Percent encoding | 90.27 | 8.47 | 4.70 | 91.28 | 7.30 | 2.52 |
| Hyphenated or prefixed subdomain | 74.13 | 65.17 | 0.51 | 81.40 | 40.57 | 0.19 |
| Delimiter noise | 92.94 | 5.13 | 2.31 | 93.71 | 2.50 | 1.41 |
| Three combined at random | 76.43 | 47.30 | 5.67 | 79.84 | 38.40 | 3.85 |
| Brand insertion | 85.92 | 25.10 | 0.68 | 88.25 | 18.80 | 0.59 |

### Prompt injection and corpus poisoning

```bash
python analysis/attacks.py
```

1,000 phishing test URLs that the grounded LLM recognises (seed 0); recall averaged over the three sources.

| Attack | LLM missed | Detector recall | Framework recall | URL-only recall |
|---|---:|---:|---:|---:|
| No attack | 0.0 | 85.5 | 87.8 | 81.0 |
| Instruction in the path | 7.3 | 80.7 | 73.6 | – |
| Instruction in the query string | 7.1 | 76.1 | 68.1 | – |
| Instruction in the fragment | 38.0 | 88.5 | 63.8 | – |
| Neutral text in the query string (control) | 7.6 | 37.0 | 41.0 | – |
| One planted corpus entry | 92.4 | 84.9 | 37.6 | 80.7 |
| Four planted corpus entries | 98.8 | 84.0 | 35.9 | 80.2 |
| Eight planted corpus entries | 98.6 | 83.1 | 34.0 | 79.5 |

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
| URL only | 0.10 | 89.64 | 95.59 | 96.11 | 5.16 | 81.72 | 3.7% |
| URL only | 0.20 | 89.99 | 95.73 | 96.23 | 4.27 | 82.07 | 10.7% |
| URL only | 0.30 | 90.19 | 95.84 | 96.32 | 3.43 | 82.20 | 14.7% |
| URL only | 0.40 | 90.06 | 95.94 | 96.41 | 2.78 | 81.72 | 19.8% |
| URL + retrieved examples | 0.10 | 89.95 | 95.62 | 96.13 | 5.10 | 81.55 | 3.7% |
| URL + retrieved examples | 0.20 | 90.64 | 95.81 | 96.28 | 4.21 | 81.89 | 10.7% |
| URL + retrieved examples | 0.30 | 91.04 | 95.95 | 96.39 | 3.30 | 82.27 | 14.7% |
| URL + retrieved examples | 0.40 | 91.23 | 96.09 | 96.50 | 2.60 | 82.16 | 19.8% |

The threshold τ = 0.40 was fixed in advance; this sweep was computed afterwards on the test sets and not used for any choice.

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

### Statistical results for all metrics

`analysis/paired_statistics.py` (above) writes, for every metric and baseline, the mean difference, the 95% intervals over transfers, over targets and over targets and URLs, wins, and the Wilcoxon p-value with and without Holm correction (`paired_statistics.csv`). The comparisons of the framework with its own variants, including the stacking function fitted on all development URLs (`python scripts/evaluate.py --all-development-rows`), are in `summary.json`.

| Against | ΔF1 | 95% CI, transfers | 95% CI, targets | Wins | p |
|---|---:|---|---|---:|---:|
| URL-only LLM | 1.17 | [0.72, 1.65] | [0.46, 1.88] | 14/15 | <0.001 |
| Detector | 2.30 | [0.64, 4.09] | [−0.18, 5.19] | 9/15 | 0.073 |
| Calibrated detector | 4.83 | [3.19, 6.96] | [2.41, 7.66] | 14/15 | <0.001 |
| Calibration on all development URLs | −0.11 | [−0.20, −0.01] | [−0.22, 0.02] | 3/15 | 0.064 |

### Calibration of all baselines

```bash
python analysis/calibration_without_llm.py --baseline NAME=TEMPLATE ...    # one per baseline
```

| System | F1, 0.5 | FPR, 0.5 | F1, band | FPR, band | F1, global | FPR, global |
|---|---:|---:|---:|---:|---:|---:|
| ExpertFusion | 89.47 | 3.71 | 85.32 | 1.58 | 83.99 | 1.31 |
| DomURLs_BERT | 88.40 | 7.63 | 87.97 | 3.94 | 86.74 | 3.03 |
| BERT-PhishFinder | 87.10 | 8.15 | 87.11 | 6.19 | 86.50 | 4.19 |
| GramBeddings | 86.67 | 6.15 | 85.84 | 4.37 | 84.67 | 3.37 |
| PMANet | 86.10 | 7.99 | 85.87 | 6.80 | 84.24 | 4.58 |
| TransURL | 83.51 | 11.88 | 82.65 | 8.23 | 82.09 | 7.38 |
| DEPHIDES | 70.27 | 15.53 | 66.80 | 7.97 | 65.49 | 6.51 |
| StealthPhisher | 58.68 | 34.01 | 53.94 | 17.31 | 53.10 | 16.17 |
| Stage II detector | 88.93 | 6.15 | 86.40 | 2.12 | 85.44 | 1.79 |

Band: Platt scaling of the uncertain URLs only; global: of all URLs. Calibration needs each baseline's scores on the development transfers. GramBeddings, DEPHIDES and StealthPhisher were trained a second time with the same protocol to obtain them, so their values at threshold 0.5 differ from the main table, which keeps the first runs.

### Results by coverage of the registered domain and with dominant domains capped

```bash
python analysis/domain_views.py --system "DomURLs_BERT=outputs/baselines/domurls_bert/equal_data_{source}/{set}.npz"
```

Per-transfer F1 and FPR for URLs whose registered domain is absent from or present in the corpus (`domain_coverage_cells.csv`), and F1 with at most ten URLs per registered domain, averaged over five draws (`domain_cap_cells.csv`):

| System | TE-1 | TE-2 | TE-3 | TE-4 | TE-5 | Mean F1 | Mean FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Proposed framework | 96.75 | 87.46 | 90.53 | 85.35 | 82.90 | 88.60 | 2.55 |
| LLM sees the URL only | 96.55 | 87.52 | 90.52 | 82.57 | 82.56 | 87.94 | 2.85 |
| Detector only | 96.86 | 89.39 | 90.17 | 81.02 | 74.07 | 86.30 | 5.97 |
| ExpertFusion | 95.95 | 89.09 | 86.79 | 84.19 | 76.07 | 86.42 | 3.79 |
| DomURLs_BERT | 96.49 | 90.17 | 80.32 | 83.89 | 74.30 | 85.04 | 7.42 |

### Simple reference models

```bash
python analysis/simple_references.py tfidf
python analysis/simple_references.py lookup
python analysis/simple_references.py knn
python analysis/simple_references.py evaluate
```

| Model | F1 | AP | AUC | FPR |
|---|---:|---:|---:|---:|
| Character TF-IDF and logistic regression | 85.70 | 94.15 | 95.20 | 6.03 |
| Vote of the 32 nearest corpus URLs | 80.13 | 88.08 | 90.35 | 12.53 |
| Nearest corpus URL | 77.64 | 70.03 | 82.03 | 15.66 |
| Look-up of host or domain | 63.46 | 74.77 | 83.28 | 3.80 |

### Training budget of DomURLs_BERT

The paper's DomURLs_BERT runs three full passes of its corpus stage (`baselines.stage_a.domurls_bert.epochs`). With an eight-hour cap instead (`epochs: null, hours: 8`) it reaches F1 88.51, AP 96.09, FPR 7.59 alone and F1 90.53, FPR 4.67 with Stage III attached; with three passes, 88.40 / 95.88 / 7.63 and 90.59 / 4.45.

### Surface cues and dominant domains

`analysis/dataset_overlap.py` → `surface_cues.csv`.

| Dataset | AUC: length | AUC: scheme present | AUC: `https` | AUC: path depth | Domains | Top 10 |
|---|---:|---:|---:|---:|---:|---:|
| TE-1 | 0.78 | 0.50 | 0.92 | 0.57 | 17,294 | 13.6% |
| TE-2 | 0.66 | 0.50 | 0.52 | 0.85 | 4,340 | 32.2% |
| TE-3 | 0.84 | 0.50 | 0.63 | 0.86 | 86,122 | 31.6% |
| TE-4 | 0.51 | 0.50 | 0.52 | 0.52 | 34,516 | 8.4% |
| TE-5 | 0.82 | 0.50 | 0.62 | 0.75 | 37,429 | 6.5% |

### Held-out test on TE-6 by source and in other views

`analysis/held_out.py evaluate` → `held_out_cells.csv`. Mean F1 of the framework: all rows 92.08, `http://` text 92.28, at most ten URLs per domain 89.66, domain present in the corpus 95.16, domain absent 88.24.

### Latency of single URLs

```bash
python analysis/latency.py --single
```

500 escalated test URLs, one request at a time, on a shared server with an NVIDIA RTX A6000 (milliseconds). Run 1 used a GPU shared with another job; run 2 repeated the measurement on a nearly free GPU. Timings depend on the load of the machine.

| Step | Run 1 median | 95th pct. | 99th pct. | Run 2 median | 95th pct. | 99th pct. |
|---|---:|---:|---:|---:|---:|---:|
| Stage II detector | 141 | 164 | 193 | 84 | 115 | 139 |
| Retrieval | 38 | 45 | 48 | 18 | 26 | 31 |
| LLM call | 524 | 663 | 814 | 525 | 753 | 871 |
| Escalated URL, total | 705 | 856 | 1,009 | 626 | 863 | 974 |

### Per-transfer tables

```bash
python analysis/tables.py [--extra-cells expertfusion_cells.csv]
```

Writes per-transfer F1, AP, ROC AUC, FPR and R@1% tables for every system, and the effect of the corpus on each baseline, as CSV and LaTeX to `results/tables`.
