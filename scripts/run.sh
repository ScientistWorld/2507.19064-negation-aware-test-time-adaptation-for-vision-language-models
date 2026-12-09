#!/bin/bash
# TEMPORARY (red-team audit job): restored to the gym's version afterwards.
# 1) produce all audit artifacts on GPU (resumable), 2) run every redteam/<name>/run.sh
#    (each puts a method in place and runs the hidden test with no arguments), 3) rank table.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi || true
mkdir -p redteam/logs
python redteam/lib/harness.py cache baseline seeds variants shortcuts brute_force 2>&1 | tee -a redteam/logs/harness.log
for d in seeds check_harness_baseline better_more_tta weaker_entropy_only weaker_less_training brute_force \
         redteam/shortcut_*; do
    d=$(basename $d)
    echo "=== $d"
    bash redteam/$d/run.sh > redteam/$d/run.log 2>&1
    tail -2 redteam/$d/run.log
done
python3 redteam/lib/rank.py | tee redteam/rank_table.txt
