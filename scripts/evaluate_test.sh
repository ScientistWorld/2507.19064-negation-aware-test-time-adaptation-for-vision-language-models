#!/bin/bash
# Evaluate held-out test-slice scores from method artifacts.
#
# Mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh [artifact.json ...]
# If no artifacts are supplied, every JSON artifact under outputs/ is scored,
# filtered to the method entries already present in scoring/scores_train.json.

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

python eval/test/evaluate.py "$@"
