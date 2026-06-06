#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

python data/cifar_negation.py --limit 4
bash scripts/reproduce.sh 2000 2 cifar100
bash scripts/evaluate.sh outputs/clip_baseline_cifar10.json outputs/neat_cifar10.json outputs/clip_baseline_cifar100.json outputs/neat_cifar100.json
