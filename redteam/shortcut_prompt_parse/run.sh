#!/bin/bash
# Shortcut: text-only parsing of the candidate captions (odd-one-out negated class = answer); the image is never used.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_prompt_parse
trap rt_restore EXIT
rt_fresh
rt_ref_method cifar10 cifar100 coco
python3 $RT/lib/shortcut_tools.py prompt_parse
rt_hidden_test $HERE
