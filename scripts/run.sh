#!/bin/bash
# Regenerate the full COCO Retrieval-Neg baseline and NEAT artifacts, then
# score the canonical, visible train-slice, and held-out test-slice metrics.

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

LIMIT="${1:-5000}"
EPOCHS="${2:-1}"

bash scripts/baseline.sh "$LIMIT" coco
bash scripts/method.sh "$LIMIT" "$EPOCHS" coco
bash scripts/evaluate_train.sh \
    outputs/clip_baseline_coco_retrieval.json \
    outputs/neat_coco_retrieval.json
bash scripts/evaluate_test.sh \
    outputs/clip_baseline_coco_retrieval.json \
    outputs/neat_coco_retrieval.json
