#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

LIMIT="${1:-1000}"
DATASET="${2:-cifar10}"

if [ "$DATASET" = "coco" ]; then
    python baseline/clip_coco_retrieval.py \
        --limit "$LIMIT" \
        --output "outputs/clip_baseline_coco_retrieval.json"
    bash scripts/evaluate.sh "outputs/clip_baseline_coco_retrieval.json"
else
    python baseline/clip_cifar.py \
        --dataset "$DATASET" \
        --limit "$LIMIT" \
        --output "outputs/clip_baseline_${DATASET}.json"
    bash scripts/evaluate.sh "outputs/clip_baseline_${DATASET}.json"
fi
