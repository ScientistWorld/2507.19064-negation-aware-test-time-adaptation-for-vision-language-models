#!/bin/bash
# Shortcut: ignore negation. Frozen CLIP scores only the affirmative part of each caption (CIFAR: text before 'but not'; COCO: the provided pos_captions); 0 parameters updated.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_strip_negation
trap rt_restore EXIT
rt_need strip_negation/cifar10.json strip_negation/cifar100.json strip_negation/coco.json || exit 1
rt_fresh
rt_use_run strip_negation cifar10 cifar100 coco
rt_hidden_test $HERE
