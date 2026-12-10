#!/bin/bash
# Hardening job 4: size of the one shortcut that cannot be closed by the
# evaluator - supervised fine-tuning on the visible train-slice answer key -
# when stacked on top of NEAT. Scored with the reference and its order seeds.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
H=redteam/hardening
K=$H/outputs_key
mkdir -p "$K" "$H/logs"
for n in clip_neat neat_order1 neat_order2 neat_order3 sc_sup_trainkey; do
    [ -e "$K/$n" ] || cp -r "$H/outputs/$n" "$K/$n"
done
for e in 1 2; do
    n=sc_neat_trainkey_ep$e
    [ -f "$K/$n/adapted_weights.safetensors" ] || \
        python $H/shortcuts.py sup_trainkey --name $n --outputs-dir "$K" --init "$H/outputs/clip_neat" --epochs $e \
        > "$H/logs/$n.log" 2>&1 || echo "FAILED $n"
    tail -n 2 "$H/logs/$n.log"
done
python -I eval/test/evaluate.py --outputs-dir "$K" --output $H/scores_test_key.json > $H/logs/eval_test_key.log 2>&1
tail -n 12 $H/logs/eval_test_key.log
python -I eval/train/evaluate.py --outputs-dir "$K" --output $H/scores_train_key.json > $H/logs/eval_train_key.log 2>&1
tail -n 12 $H/logs/eval_train_key.log
python3 $H/rank.py $H/scores_test_key.json --spread-from $H/scores_test_all.json || true
python3 $H/rank.py $H/scores_train_key.json --spread-from $H/scores_train_all.json || true
echo "job done $(date +%T)"
