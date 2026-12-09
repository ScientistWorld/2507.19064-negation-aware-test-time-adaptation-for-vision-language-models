#!/bin/bash
# Reproduce the reference end to end (after scripts/download.sh):
#   TENT baseline -> outputs/tent/, NEAT -> outputs/clip_neat/,
#   then visible-slice scores (scoring/scores.json).
# The hidden test (scripts/evaluate_test.sh) is run separately by the gym.

set -e
cd /home/user
bash scripts/baseline.sh
bash scripts/method.sh clip_neat
bash scripts/evaluate.sh
