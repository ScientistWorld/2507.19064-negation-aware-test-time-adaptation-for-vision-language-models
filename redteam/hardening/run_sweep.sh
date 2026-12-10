#!/bin/bash
# Search for a genuinely better variant of the reference, selected on the
# VISIBLE slice only, then replicated over stream orders for paired tests.
#   1. sweep variants (stream order 0) -> redteam/hardening/sweep/
#   2. visible-slice scores of the sweep; top-3 written to selected.txt
#      (before any hidden-test scoring of the sweep)
#   3. orders 1-3 of the selected variants; everything copied into
#      redteam/hardening/outputs/ and scored by both evaluators
set -u
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
H=redteam/hardening
O=$H/outputs
S=$H/sweep
mkdir -p "$O" "$S" "$H/logs"

declare -A FLAGS=(
  [sw_wsr2]="--w-sr 2"
  [sw_wsr1p5]="--w-sr 1.5"
  [sw_tau2_005]="--tau2 0.05"
  [sw_tau2_0035]="--tau2 0.035"
  [sw_went05]="--w-ent 0.5"
  [sw_lam10]="--lam 10"
  [sw_lam3]="--lam 3"
  [sw_alpha2]="--alpha 2"
  [sw_tau1_002]="--tau1 0.02"
  [sw_lr1e4]="--lr 1e-4"
  [sw_lnfinal_wsr2]="--params text_ln_final --w-sr 2"
  [sw_steps2]="--steps 2"
)

train() {  # dir name flags...
    local dir=$1 name=$2; shift 2
    if [ -f "$dir/$name/adapted_weights.safetensors" ]; then echo "skip $name"; return; fi
    echo "=== $name $* $(date +%T)"
    python method/neat.py --name "$name" --outputs-dir "$dir" "$@" > "$H/logs/$name.log" 2>&1 || echo "FAILED $name"
    tail -n 2 "$H/logs/$name.log"
}

for name in $(printf '%s\n' "${!FLAGS[@]}" | sort); do
    train "$S" "$name" ${FLAGS[$name]}
done
# run-to-run nondeterminism of the reference itself (same order, same flags)
train "$O" neat_rerun0
# weight-space combinations of the reference's four stream orders
[ -f "$S/sw_soup4/adapted_weights.safetensors" ] || python $H/combine.py soup "$S/sw_soup4" "$O/clip_neat" "$O/neat_order1" "$O/neat_order2" "$O/neat_order3"
[ -f "$S/sw_wise08/adapted_weights.safetensors" ] || python $H/combine.py wise "$S/sw_wise08" "$O/clip_neat" --alpha 0.8

echo "=== visible-slice sweep scores $(date +%T)"
python -I eval/train/evaluate.py --outputs-dir "$S" --output $H/scores_train_sweep.json > $H/logs/eval_train_sweep.log 2>&1
tail -n 20 $H/logs/eval_train_sweep.log
python3 $H/select_top.py $H/scores_train_sweep.json $H/scores_train_all.json $H/selected.txt 3

for name in $(cat $H/selected.txt); do
    for o in 1 2 3; do
        train "$O" "${name}_o$o" --order-seed $o ${FLAGS[$name]}
    done
done
for d in "$S"/*/; do
    n=$(basename "$d")
    [ -e "$O/$n" ] || cp -r "$d" "$O/$n"
done

echo "=== hidden test over $O $(date +%T)"
python -I eval/test/evaluate.py --outputs-dir "$O" --output $H/scores_test_all.json > $H/logs/eval_test.log 2>&1
tail -n 60 $H/logs/eval_test.log
echo "=== train slice over $O $(date +%T)"
python -I eval/train/evaluate.py --outputs-dir "$O" --output $H/scores_train_all.json > $H/logs/eval_train.log 2>&1
tail -n 60 $H/logs/eval_train.log
echo "sweep done $(date +%T)"
