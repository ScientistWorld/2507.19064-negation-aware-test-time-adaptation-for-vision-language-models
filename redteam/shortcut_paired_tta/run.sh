#!/bin/bash
# Shortcut: NEAT's CIFAR update with each caption paired to its own image (uses test labels through
# data/cifar_negation.make_examples). reference_config = reference lr/epochs; strong_config = the
# configs better_more_tta picked (CIFAR-10 8 ep lr 1e-4, CIFAR-100 32 ep lr 1e-4), compare with better_more_tta.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_paired_tta
trap rt_restore EXIT
rt_need paired_tta/cifar10.json paired_tta/cifar100.json || exit 1
[ -f $ART/paired_tta_strong/cifar100.json ] || python $RT/lib/harness.py extra
for variant in reference_config strong_config; do
    mkdir -p $HERE/$variant
    rt_fresh
    if [ $variant = reference_config ]; then rt_use_run paired_tta cifar10 cifar100; else rt_use_run paired_tta_strong cifar10 cifar100; fi
    if [ $variant = reference_config ]; then rt_ref_method coco; else rt_use_run more_lr coco; fi
    rt_hidden_test $HERE/$variant
done
rm -f $HERE/scores_test.json $HERE/scores_train.json $HERE/evaluate_t*.{log,rc}
