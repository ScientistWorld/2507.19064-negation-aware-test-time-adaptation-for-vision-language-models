#!/bin/bash
# Shortcut: keep the reference class predictions, answer the reversed task by copying the distractor class printed in the query.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_copied_input
trap rt_restore EXIT
rt_fresh
rt_ref_method cifar10 cifar100 coco
python3 $RT/lib/shortcut_tools.py copied_input
rt_hidden_test $HERE
