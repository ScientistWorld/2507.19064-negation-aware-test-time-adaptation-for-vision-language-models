#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh [limit] [epochs] [dataset] [lr]

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

LIMIT="${1:-1000}"
DATASET="${3:-cifar10}"

if [ "$DATASET" = "coco" ]; then
    EPOCHS="${2:-1}"
    LR="${4:-2e-4}"
    python method/neat_coco.py \
        --limit "$LIMIT" \
        --epochs "$EPOCHS" \
        --lr "$LR" \
        --output "outputs/neat_coco_retrieval.json"
    bash scripts/evaluate.sh \
        "outputs/clip_baseline_coco_retrieval.json" \
        "outputs/neat_coco_retrieval.json"
    exit 0
fi

if [ "$DATASET" = "cifar100" ]; then
    DEFAULT_EPOCHS=8
    DEFAULT_LR=1e-4
else
    DEFAULT_EPOCHS=1
    DEFAULT_LR=1e-5
fi

EPOCHS="${2:-$DEFAULT_EPOCHS}"
LR="${4:-$DEFAULT_LR}"
python method/neat_cifar.py \
    --dataset "$DATASET" \
    --limit "$LIMIT" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --method-name clip_neat \
    --output "outputs/neat_${DATASET}.json"
bash scripts/evaluate.sh "outputs/clip_baseline_${DATASET}.json" "outputs/neat_${DATASET}.json"
