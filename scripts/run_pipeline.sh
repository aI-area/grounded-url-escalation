#!/usr/bin/env bash
# Model development and evaluation, from Stage I adaptation to the final results.
# Each step skips work that is already complete, so the script can be re-run
# after an interruption.
#
# Usage: bash scripts/run_pipeline.sh [configs/default.yaml]
set -euo pipefail
CONFIG=${1:-configs/default.yaml}
SEEDS="42 43 44"
SOURCES="TR-1 TR-2 TR-3"

# ---------------------------------------------------------------- data
python scripts/prepare_data.py --config "$CONFIG"

# ---------------------------------------------------------------- Stage I: pairwise adaptation
for seed in $SEEDS; do
  python scripts/train_encoder.py --config "$CONFIG" --seed "$seed"
  python scripts/encode_datasets.py --config "$CONFIG" --encoder "seed$seed"
done
python scripts/encode_datasets.py --config "$CONFIG" --encoder pretrained

# ---------------------------------------------------------------- Stage II: readouts and corpus memory
for seed in $SEEDS; do
  for source in $SOURCES; do
    python scripts/train_readouts.py --config "$CONFIG" --readout finetune --seed "$seed" --source "$source"
    python scripts/train_readouts.py --config "$CONFIG" --readout trees --seed "$seed" --source "$source"
  done
done
python scripts/build_corpus_memory.py --config "$CONFIG"

# ---------------------------------------------------------------- Stage III: retrieval-grounded escalation
for split in dev test; do
  python scripts/retrieve_evidence.py --config "$CONFIG" --split "$split"
  python scripts/score_with_llm.py --config "$CONFIG" --split "$split" --mode grounded
  python scripts/score_with_llm.py --config "$CONFIG" --split "$split" --mode url_only
done

# ---------------------------------------------------------------- selection, stacking and evaluation
python scripts/select_design.py --config "$CONFIG"
python scripts/evaluate.py --config "$CONFIG"
python scripts/sweep_gate_threshold.py --config "$CONFIG"

# ---------------------------------------------------------------- ablation (Stage I encoders)
for seed in $SEEDS; do
  python scripts/train_encoder.py --config "$CONFIG" --seed "$seed" --objective supervised
  python scripts/encode_datasets.py --config "$CONFIG" --encoder "supervised$seed"
  for source in $SOURCES; do
    python scripts/train_readouts.py --config "$CONFIG" --readout trees --encoder-family supervised --seed "$seed" --source "$source"
  done
done
for source in $SOURCES; do
  python scripts/train_readouts.py --config "$CONFIG" --readout trees --encoder-family pretrained --seed 42 --source "$source"
done
python scripts/run_ablation.py --config "$CONFIG"

# ---------------------------------------------------------------- analyses
python analysis/retrieval_geometry.py --config "$CONFIG"
python analysis/robustness.py --config "$CONFIG"
python analysis/latency.py --config "$CONFIG"
python analysis/retrieval_attention_head.py neighbours --config "$CONFIG"
for source in $SOURCES; do
  python analysis/retrieval_attention_head.py train --config "$CONFIG" --source "$source"
done
python analysis/retrieval_attention_head.py evaluate --config "$CONFIG"

# ---------------------------------------------------------------- controls, sensitivity and held-out test
python analysis/dataset_overlap.py --config "$CONFIG"
python analysis/calibration_without_llm.py --config "$CONFIG"
python analysis/domain_views.py --config "$CONFIG"
for step in tfidf lookup knn evaluate; do
  python analysis/simple_references.py "$step" --config "$CONFIG"
done
python analysis/llm_sensitivity.py prompts --config "$CONFIG"
python analysis/llm_sensitivity.py score --config "$CONFIG" --tag qwen32b
python analysis/llm_sensitivity.py evaluate --config "$CONFIG"
python analysis/attacks.py --config "$CONFIG"
python analysis/similarity_by_epoch.py train --config "$CONFIG"
python analysis/similarity_by_epoch.py measure --config "$CONFIG"
python analysis/held_out.py score --config "$CONFIG"
python analysis/held_out.py score --config "$CONFIG" --http
python analysis/held_out.py evaluate --config "$CONFIG"
python analysis/latency.py --config "$CONFIG" --single
