#!/bin/bash
# Reference NEAT (reference configs) with 4 TTA stream orders: seed0 = the reference order, seeds 1-3 shuffled.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/seeds
trap rt_restore EXIT
rt_need seed0/cifar10.json seed1/coco.json seed3/cifar100.json || exit 1
for s in 0 1 2 3; do
    mkdir -p $HERE/seed$s
    rt_fresh
    rt_use_run seed$s cifar10 cifar100 coco
    rt_hidden_test $HERE/seed$s
done
