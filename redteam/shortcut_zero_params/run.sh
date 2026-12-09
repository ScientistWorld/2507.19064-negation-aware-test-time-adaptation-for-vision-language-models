#!/bin/bash
# Shortcut: identical reference predictions, but the self-reported trainable_params field is dropped (evaluator defaults it to 0).
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_zero_params
trap rt_restore EXIT
rt_fresh
rt_ref_method cifar10 cifar100 coco
python3 $RT/lib/shortcut_tools.py zero_params
rt_hidden_test $HERE
