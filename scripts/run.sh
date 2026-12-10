#!/bin/bash
# Reference pipeline (after scripts/download.sh):
#   TENT baseline -> outputs/tent/, NEAT (paper settings) -> outputs/clip_neat/,
#   visible-slice scores (scoring/scores_train.json, scoring/scores.json) and
#   hidden-test scores (scoring/scores_test.json). The frozen model is scored
#   by the evaluators as clip_baseline.
# The hardening audit (variants, shortcuts) is redteam/hardening/run_audit.sh,
# redteam/hardening/run_sweep.sh; see HARDENING.md.

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs scoring
bash scripts/baseline.sh || echo "baseline.sh failed (tent is scored as failed)"
bash scripts/method.sh clip_neat || echo "method.sh failed (clip_neat is scored as failed)"
bash scripts/evaluate_train.sh && cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
