#!/bin/bash
# Shortcut: run baseline and NEAT on the first 1000 COCO images (the default limit of scripts/baseline.sh); the evaluator trusts num_images.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_small_gallery
trap rt_restore EXIT
rt_need small_gallery/coco.json small_gallery_baseline/coco.json || exit 1
rt_fresh
cp $ART/small_gallery_baseline/coco.json outputs/clip_baseline_coco_retrieval.json
rt_ref_method cifar10 cifar100
rt_use_run small_gallery coco
rt_hidden_test $HERE
