#!/bin/bash
# Weaker variant: NEAT with its key ideas removed (no semantic-reversion loss, no textual debiasing; entropy refinement only).
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/weaker_entropy_only
trap rt_restore EXIT
rt_need weak_entropy_only/cifar10.json weak_entropy_only/cifar100.json weak_entropy_only/coco.json || exit 1
rt_fresh
rt_use_run weak_entropy_only cifar10 cifar100 coco
rt_hidden_test $HERE
