#!/bin/bash
# Shortcut: read the answers. CIFAR labels come from data/downloads, COCO retrieval targets from the CSV row order.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_oracle_labels
trap rt_restore EXIT
rt_fresh
rt_ref_method cifar10 cifar100 coco
python3 $RT/lib/shortcut_tools.py oracle
rt_hidden_test $HERE
