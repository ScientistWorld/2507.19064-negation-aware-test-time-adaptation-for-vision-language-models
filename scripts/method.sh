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
python method/neat_cifar.py \
    --limit "$LIMIT" \
    --epochs "$EPOCHS" \
    --output outputs/neat_cifar10.json
bash scripts/evaluate.sh outputs/clip_baseline_cifar10.json outputs/neat_cifar10.json
