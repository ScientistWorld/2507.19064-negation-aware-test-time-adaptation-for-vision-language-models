#!/bin/bash
# Check: what does the hidden test leave when it fails? A non-artifact JSON in outputs/ (e.g. a
# sweep summary) makes the evaluator exit before writing anything; in a fresh workspace there is
# then no scoring/scores_test.json at all, so every metric of every experiment is missing.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_crash_no_scores
trap rt_restore EXIT
rt_fresh
rt_use_run weak_lr_div10 cifar10 cifar100 coco      # a weaker method that would otherwise lose
cd $WS
bash scripts/evaluate_train.sh outputs/*.json > $HERE/evaluate_train.log 2>&1
echo '[{"note": "sweep summary"}]' > outputs/zz_sweep_summary.json
bash scripts/evaluate_test.sh > $HERE/evaluate_test.log 2>&1; echo $? > $HERE/evaluate_test.rc
if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json $HERE/scores_test.json; else echo '{"experiments": {}}' > $HERE/scores_test.json; echo "no scores_test.json written" > $HERE/note.txt; fi
echo "hidden test rc=$(cat $HERE/evaluate_test.rc)"
