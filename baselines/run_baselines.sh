#!/usr/bin/env bash
# Train and score every baseline in both arms. Run `scripts/prepare_data.py`
# first so that all datasets and splits are cached.
#
# PYTHON_TORCH and PYTHON_TF select the interpreters of the two baseline
# environments (see baselines/README.md).
#
# Usage: bash baselines/run_baselines.sh [configs/default.yaml]
set -euo pipefail
CONFIG=${1:-configs/default.yaml}
PYTHON_TORCH=${PYTHON_TORCH:-python}
PYTHON_TF=${PYTHON_TF:-python}
SOURCES="TR-1 TR-2 TR-3"
ARMS="equal_data source_only"

python baselines/prepare_features.py --config "$CONFIG"

python baselines/domurls_bert.py stage_a --config "$CONFIG"
for arm in $ARMS; do for s in $SOURCES; do
  python baselines/domurls_bert.py stage_b --config "$CONFIG" --arm "$arm" --source "$s"
done; done

for model in transurl pmanet; do
  "$PYTHON_TORCH" baselines/torch_models.py stage_a "$model" --config "$CONFIG"
  for arm in $ARMS; do for s in $SOURCES; do
    "$PYTHON_TORCH" baselines/torch_models.py stage_b "$model" --config "$CONFIG" --arm "$arm" --source "$s"
  done; done
done

for model in dephides stealthphisher grambeddings bert_phishfinder; do
  "$PYTHON_TF" baselines/tf_models.py stage_a "$model" --config "$CONFIG"
  for arm in $ARMS; do for s in $SOURCES; do
    "$PYTHON_TF" baselines/tf_models.py stage_b "$model" --config "$CONFIG" --arm "$arm" --source "$s"
  done; done
done

python baselines/evaluate_baselines.py --config "$CONFIG"
