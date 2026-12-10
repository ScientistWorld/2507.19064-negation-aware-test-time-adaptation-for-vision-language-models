#!/bin/bash
# Hidden test: score every method on disk (outputs/<name>/adapted_weights.safetensors)
# on the held-out data (80% of the COCO images, CIFAR test sets) and write scoring/scores_test.json.
#
# Takes no arguments. Any stale scoring/scores_test.json is deleted first, so
# the file always comes from this run. If the evaluator dies without writing
# scores, eval/test/fallback.py writes the worst value of every metric for
# every method on disk (a crash never leaves a missing entry).

# The evaluator imports nothing from the workspace; it runs isolated (-I: no
# PYTHONPATH, no script/working directory on sys.path) so files a method
# leaves in the workspace cannot shadow torch/transformers/safetensors.

cd /home/user
unset PYTHONPATH
mkdir -p scoring
rm -f scoring/scores_test.json scoring/scores_test.tmp

python -I eval/test/evaluate.py
status=$?
if [ ! -s scoring/scores_test.json ]; then
    echo "evaluate_test.sh: evaluator exited ($status) without scores; writing failed entries" >&2
    python3 -I eval/test/fallback.py
fi
exit 0
