#!/bin/bash
# Score the visible train split and held-out test split from existing method
# artifacts. The evaluator discovers every JSON artifact under outputs/.

set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
