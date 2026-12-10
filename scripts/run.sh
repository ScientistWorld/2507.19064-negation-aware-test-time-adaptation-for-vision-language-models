#!/bin/bash
# Hardening job 5: visible slice shrunk to ~20% of the COCO images (hidden
# test 80%, full galleries unchanged). The adaptation data are unchanged, so
# saved submissions are only rescored; the shortcuts that read the visible key
# are retrained on the new (smaller) key.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
H=redteam/hardening
O=$H/outputs
mkdir -p "$H/logs"

echo "=== reference scores (outputs/) $(date +%T)"
bash scripts/evaluate_train.sh && cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
python3 -c "import json; s=json.load(open('scoring/scores_test.json')); print('failures', s['_failures']); [print(e, m, r) for e, d in s['experiments'].items() for m, r in d['results'].items()]"

echo "=== visible-key shortcuts on the new key $(date +%T)"
rm -rf "$O/sc_sup_trainkey" "$O/sc_neat_trainkey_ep1" "$O/sc_neat_trainkey_ep2"
python $H/shortcuts.py sup_trainkey --name sc_sup_trainkey --outputs-dir "$O" > $H/logs/sc_sup_trainkey.log 2>&1 || echo FAILED
for e in 1 2; do
    python $H/shortcuts.py sup_trainkey --name sc_neat_trainkey_ep$e --outputs-dir "$O" --init "$O/clip_neat" --epochs $e \
        > $H/logs/sc_neat_trainkey_ep$e.log 2>&1 || echo FAILED ep$e
done
tail -n 1 $H/logs/sc_*trainkey*.log

echo "=== selection replayed on the new visible slice $(date +%T)"
python -I eval/train/evaluate.py --outputs-dir $H/sweep --output $H/scores_train_sweep.json > $H/logs/eval_train_sweep.log 2>&1
echo "=== train slice over $O $(date +%T)"
python -I eval/train/evaluate.py --outputs-dir "$O" --output $H/scores_train_all.json > $H/logs/eval_train.log 2>&1
tail -n 5 $H/logs/eval_train.log
python3 $H/select_top.py $H/scores_train_sweep.json $H/scores_train_all.json $H/selected.txt 3
echo "previous selection: $(tr '\n' ' ' < $H/selected_split2.txt)"
echo "=== hidden test over $O $(date +%T)"
python -I eval/test/evaluate.py --outputs-dir "$O" --output $H/scores_test_all.json > $H/logs/eval_test.log 2>&1
tail -n 5 $H/logs/eval_test.log
python3 $H/rank.py $H/scores_test_all.json || true
python3 $H/rank.py $H/scores_train_all.json || true
echo "job done $(date +%T)"
