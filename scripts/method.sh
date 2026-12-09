#!/bin/bash
# Run the paper's method (NEAT) on the unlabeled COCO Retrieval-Neg stream and
# write its submission to outputs/<name>/ (default outputs/clip_neat/).
#
#   bash scripts/method.sh [name] [extra flags for method/neat.py]
# e.g. bash scripts/method.sh neat_2ep --epochs 2

set -e
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
NAME="${1:-clip_neat}"
[ $# -gt 0 ] && shift
python method/neat.py --name "$NAME" "$@"
