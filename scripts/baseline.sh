#!/bin/bash
# Baselines.
#  * Frozen CLIP ViT-B/32 needs no run: the evaluators always score it as
#    clip_baseline from the verified pretrained checkpoint.
#  * TENT-style entropy-minimization TTA (one of the paper's TTA comparisons)
#    on the same unlabeled stream and parameters -> outputs/tent/.
#
#   bash scripts/baseline.sh

set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
python baseline/tent.py --name tent
