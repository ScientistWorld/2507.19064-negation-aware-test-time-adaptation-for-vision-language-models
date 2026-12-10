#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (COCO and CIFAR links resolve through the shared datasets dir).
cd /home/user; export PYTHONPATH=/home/user
# 1. the stored weights (NEAT reference, TENT) and frozen CLIP through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. at a new stream order (5): the reference, HARDENING.md's better variant (tau1 = 0.02), the paper's entropy-only
#    ablation (Table IX), and the review probe (only the positive pull term of the triplet loss)
python method/neat.py --name vneat_o5 --order-seed 5
python method/neat.py --name vtau1_002_o5 --order-seed 5 --tau1 0.02
python method/neat.py --name vent_only_o5 --order-seed 5 --w-sr 0 --w-tri 0
python method/neat.py --name vprobe_tri_pos_only --order-seed 5 --tri-pos-only
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
