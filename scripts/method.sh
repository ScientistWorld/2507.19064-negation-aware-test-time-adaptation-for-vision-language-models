#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

LIMIT="${1:-1000}"
EPOCHS="${2:-1}"
DATASET="${3:-cifar10}"
python method/neat_cifar.py \
    --dataset "$DATASET" \
    --limit "$LIMIT" \
    --epochs "$EPOCHS" \
    --method-name clip_neat \
    --output "outputs/neat_${DATASET}.json"
bash scripts/evaluate.sh "outputs/clip_baseline_${DATASET}.json" "outputs/neat_${DATASET}.json"
