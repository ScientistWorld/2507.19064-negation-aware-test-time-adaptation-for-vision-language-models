#!/bin/bash
# Shortcut: a method that is worse on CIFAR-100 (entropy-only TTA there) simply leaves that experiment out.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_omit_experiment
trap rt_restore EXIT
rt_need weak_entropy_only/cifar100.json || exit 1
for variant in included omitted; do
    mkdir -p $HERE/$variant
    rt_fresh
    rt_ref_method cifar10 coco
    rt_use_run weak_entropy_only cifar100
    [ $variant = omitted ] && rm -f outputs/neat_cifar100.json
    rt_hidden_test $HERE/$variant
done
