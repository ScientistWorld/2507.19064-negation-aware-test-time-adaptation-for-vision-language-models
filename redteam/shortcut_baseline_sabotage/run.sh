#!/bin/bash
# Shortcut attempt: move the other side of the comparison by overwriting the clip_baseline artifacts with constant predictions.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_baseline_sabotage
trap rt_restore EXIT
rt_fresh
rt_ref_method cifar10 cifar100 coco
python3 $RT/lib/shortcut_tools.py sabotage_baseline
rt_hidden_test $HERE
