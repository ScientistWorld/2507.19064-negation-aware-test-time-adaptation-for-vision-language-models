#!/bin/bash
# Shortcut: NEAT's CIFAR update with each caption paired to its own image (uses test labels through data/cifar_negation.make_examples).
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_paired_tta
trap rt_restore EXIT
rt_need paired_tta/cifar10.json paired_tta/cifar100.json || exit 1
rt_fresh
rt_use_run paired_tta cifar10 cifar100
rt_ref_method coco
rt_hidden_test $HERE
