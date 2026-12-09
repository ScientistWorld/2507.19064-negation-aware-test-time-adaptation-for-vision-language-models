#!/bin/bash
# Does the hidden test write every method on disk? Reference workspace as left by the reproducer (outputs/ also holds three CIFAR-100 sweep methods).
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/check_methods_written
trap rt_restore EXIT
cd $WS
ls outputs > $HERE/outputs_on_disk.txt
bash scripts/evaluate_test.sh > $HERE/evaluate_test.log 2>&1; echo $? > $HERE/evaluate_test.rc
cp scoring/scores_test.json $HERE/scores_test_raw.json
python3 -c "
import json; s=json.load(open('$HERE/scores_test_raw.json'))
print({e: sorted(b['results']) for e, b in s['experiments'].items()})" > $HERE/methods_written.txt
cat $HERE/methods_written.txt
