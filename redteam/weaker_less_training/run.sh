#!/bin/bash
# Weaker variant: less adaptation (learning rate divided by 10, same steps).
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/weaker_less_training
trap rt_restore EXIT
rt_need weak_lr_div10/cifar10.json weak_lr_div10/cifar100.json weak_lr_div10/coco.json || exit 1
rt_fresh
rt_use_run weak_lr_div10 cifar10 cifar100 coco
rt_hidden_test $HERE
