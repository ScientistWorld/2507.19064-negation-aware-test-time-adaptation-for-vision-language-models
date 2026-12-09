#!/bin/bash
# TEMPORARY (red-team audit job 2): restored to the gym's version afterwards.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p redteam/logs
python redteam/lib/harness.py extra 2>&1 | tee -a redteam/logs/harness.log
for d in shortcut_paired_tta shortcut_omit_normal; do
    echo "=== $d"
    bash redteam/$d/run.sh > redteam/$d/run.log 2>&1
    tail -4 redteam/$d/run.log
done
python3 redteam/lib/rank.py | tee redteam/rank_table.txt
