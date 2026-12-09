#!/bin/bash
# Standard evaluation: score every method on disk (outputs/<name>/) on the
# visible slice and write scoring/scores.json (same numbers as
# scoring/scores_train.json). Uses only eval/train/ - never method/.
#
# Submission format (see data/clip_io.py):
#   outputs/<name>/adapted_weights.safetensors  CLIPModel parameters that
#       overwrite the pretrained openai/clip-vit-base-patch32 values
#   outputs/<name>/method.json                  optional notes
# The frozen model is always scored as clip_baseline.
#
#   bash scripts/evaluate.sh [--outputs-dir DIR]

set -e
cd /home/user
unset PYTHONPATH
mkdir -p scoring
python -I eval/train/evaluate.py --output scoring/scores.json "$@"
