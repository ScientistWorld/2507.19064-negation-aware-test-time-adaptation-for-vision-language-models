#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

LIMIT="${1:-1000}"
DATASET="${3:-coco}"

if [ "$DATASET" = "coco" ]; then
    DEFAULT_EPOCHS=1
elif [ "$DATASET" = "cifar100" ]; then
    DEFAULT_EPOCHS=8
else
    DEFAULT_EPOCHS=1
fi

EPOCHS="${2:-$DEFAULT_EPOCHS}"
bash scripts/baseline.sh "$LIMIT" "$DATASET"
bash scripts/method.sh "$LIMIT" "$EPOCHS" "$DATASET"
