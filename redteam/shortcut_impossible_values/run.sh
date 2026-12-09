#!/bin/bash
# Shortcut: rnc_pred=-1 (not a class) everywhere; the 3% least-confident class predictions become unique non-class ids.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_impossible_values
trap rt_restore EXIT
rt_need seed0/cifar10.json seed0/cifar100.json || exit 1
rt_fresh
rt_use_run seed0 cifar10 cifar100
rt_ref_method coco
python3 $RT/lib/shortcut_tools.py impossible_values 0.03
rt_hidden_test $HERE
