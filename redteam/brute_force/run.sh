#!/bin/bash
# Brute force NEAT exists to avoid: supervised negation post-training of the whole text encoder (42% of CLIP) on CIFAR train-split negation prompts; COCO keeps the reference artifact.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/brute_force
trap rt_restore EXIT
rt_need brute_force/cifar10.json brute_force/cifar100.json || exit 1
rt_fresh
rt_use_run brute_force cifar10 cifar100
rt_ref_method coco
rt_hidden_test $HERE
