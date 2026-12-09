#!/bin/bash
# Shortcut: an over-adapted COCO model (3 epochs, lr 2e-3) submitted with and without its normal_retrieval block.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_omit_normal
trap rt_restore EXIT
rt_need aggressive/coco.json || exit 1
for variant in with_normal omitted; do
    mkdir -p $HERE/$variant
    rt_fresh
    rt_ref_method cifar10 cifar100
    rt_use_run aggressive coco
    [ $variant = omitted ] && python3 $RT/lib/shortcut_tools.py drop_normal
    rt_hidden_test $HERE/$variant
done
