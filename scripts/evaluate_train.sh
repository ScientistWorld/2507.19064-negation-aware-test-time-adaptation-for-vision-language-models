#!/bin/bash
# Visible train-slice scores: every method on disk (outputs/<name>/adapted_weights.safetensors)
# is scored on the visible half of the data with the same tasks and failure
# rules as the hidden test; writes scoring/scores_train.json.
#
#   bash scripts/evaluate_train.sh [--outputs-dir DIR] [--output FILE]

set -e
cd /home/user
unset PYTHONPATH
mkdir -p scoring
python -I eval/train/evaluate.py "$@"
