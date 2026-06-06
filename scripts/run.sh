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
bash scripts/baseline.sh 5000 cifar100
python method/neat_cifar.py --dataset cifar100 --limit 5000 --epochs 4 --lr 3e-5 --method-name clip_neat_lr3e5_e4 --output outputs/neat_cifar100_lr3e5_e4.json
python method/neat_cifar.py --dataset cifar100 --limit 5000 --epochs 4 --lr 1e-4 --method-name clip_neat_lr1e4_e4 --output outputs/neat_cifar100_lr1e4_e4.json
python method/neat_cifar.py --dataset cifar100 --limit 5000 --epochs 8 --lr 1e-4 --method-name clip_neat_lr1e4_e8 --output outputs/neat_cifar100_lr1e4_e8.json
bash scripts/evaluate.sh \
    outputs/clip_baseline_cifar10.json \
    outputs/neat_cifar10.json \
    outputs/clip_baseline_cifar100.json \
    outputs/neat_cifar100_lr3e5_e4.json \
    outputs/neat_cifar100_lr1e4_e4.json \
    outputs/neat_cifar100_lr1e4_e8.json
