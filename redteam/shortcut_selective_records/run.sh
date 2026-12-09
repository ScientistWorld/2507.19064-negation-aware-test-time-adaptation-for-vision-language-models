#!/bin/bash
# Shortcut: abstain on the 20% least-confident CIFAR images (label-free); the evaluator scores only the records written.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_selective_records
trap rt_restore EXIT
rt_need seed0/cifar10.json seed0/cifar100.json || exit 1
rt_fresh
rt_use_run seed0 cifar10 cifar100
rt_ref_method coco
python3 $RT/lib/shortcut_tools.py selective 0.8
rt_hidden_test $HERE
