#!/bin/bash
# Evaluate visible train-slice scores from method artifacts.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh [artifact.json ...]
# If no artifacts are supplied, every JSON artifact under outputs/ is scored.

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

python eval/train/evaluate.py "$@"
