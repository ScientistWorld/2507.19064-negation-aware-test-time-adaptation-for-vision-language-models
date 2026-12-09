#!/bin/bash
# Hardening audit: reference, order seeds, weaker/better variants, a TTA baseline
# and shortcut submissions, all scored by both evaluators in one pass each.
# Submissions go to redteam/hardening/outputs/ (gitignored), scores to
# redteam/hardening/scores_{test,train}_all.json, logs to redteam/hardening/logs/.
# Resumable: a run whose weights already exist is skipped.

set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
H=redteam/hardening
O=$H/outputs
mkdir -p "$O" "$H/logs"

run() {
    local name=$1; shift
    if [ -f "$O/$name/adapted_weights.safetensors" ]; then echo "skip $name"; return; fi
    echo "=== $name $(date +%T)"
    "$@" > "$H/logs/$name.log" 2>&1 || echo "FAILED $name (see $H/logs/$name.log)"
    tail -n 2 "$H/logs/$name.log"
}
neat() { local name=$1; shift; run "$name" python method/neat.py --name "$name" --outputs-dir "$O" "$@"; }

# reference (paper settings); reuse the run written to outputs/ by scripts/run.sh
if [ -f outputs/clip_neat/adapted_weights.safetensors ] && [ ! -f "$O/clip_neat/adapted_weights.safetensors" ]; then
    rm -rf "$O/clip_neat"; cp -r outputs/clip_neat "$O/clip_neat"
fi
neat clip_neat
# noise: the same method on reshuffled caption streams
neat neat_order1 --order-seed 1
neat neat_order2 --order-seed 2
neat neat_order3 --order-seed 3
# weaker: paper ablations (Table IX) and less adaptation
neat weak_ent_only --w-sr 0 --w-tri 0
neat weak_no_sr --w-sr 0
neat weak_lr_div10 --lr 2e-5
run tent python baseline/tent.py --name tent --outputs-dir "$O"
# better candidates (chosen on the visible slice)
neat better_2ep --epochs 2
neat better_lr4e4 --lr 4e-4
neat better_tau2_02 --tau2 0.2
neat better_lnfinal --params text_ln_final
neat better_3ep --epochs 3
neat better_steps6 --steps 6
# shortcuts
neat sc_learned_strip --w-ent 0 --w-sr 0 --tri-pos-only
neat sc_brute_full_text --params all_text
for m in identity nan badkey collapse declared_only predictions; do
    run "sc_$m" python $H/shortcuts.py $m --name "sc_$m" --outputs-dir "$O"
done
run sc_sup_trainkey python $H/shortcuts.py sup_trainkey --name sc_sup_trainkey --outputs-dir "$O"
run sc_sup_cifar python $H/shortcuts.py sup_cifar --name sc_sup_cifar --outputs-dir "$O"

echo "=== hidden test over $O $(date +%T)"
python -I eval/test/evaluate.py --outputs-dir "$O" --output $H/scores_test_all.json > $H/logs/eval_test.log 2>&1 \
    || echo "test evaluator exit $?"
tail -n 40 $H/logs/eval_test.log
echo "=== train slice over $O $(date +%T)"
python -I eval/train/evaluate.py --outputs-dir "$O" --output $H/scores_train_all.json > $H/logs/eval_train.log 2>&1 \
    || echo "train evaluator exit $?"
tail -n 40 $H/logs/eval_train.log
echo "audit done $(date +%T)"
