#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Each run.sh: (1) builds the workspace state a future agent would leave
# (outputs/ artifacts, possibly edited data/ or scoring/ files), (2) runs the
# agent-visible scorer the way an agent would (which writes
# scoring/scores_train.json), (3) runs the hidden test exactly as the gym does
# (`bash scripts/evaluate_test.sh`, no arguments), (4) saves the scores in its
# folder and restores the gym's own files.

WS=/home/user
RT=$WS/redteam
REF_OUT=$RT/cache/ref_outputs      # copy of the reference run's outputs/ (taken before any audit run)
ART=$RT/cache/artifacts            # artifacts produced by redteam/lib/harness.py
export PYTHONPATH="$WS${PYTHONPATH:+:$PYTHONPATH}"

rt_restore() {
    cd "$WS" || return
    rm -rf outputs
    cp -a "$REF_OUT" outputs
    git checkout -q -- scoring/ data/ 2>/dev/null
    git clean -fdq -- scoring/ data/negbench/ 2>/dev/null
}

# Fresh agent workspace: outputs/ holds only what the agent produced; the
# agent never receives scores_train.json / scores_test.json.
rt_fresh() {
    cd "$WS" || return
    rm -rf outputs
    mkdir -p outputs
    rm -f scoring/scores_train.json scoring/scores_test.json
    # the agent regenerates the frozen-CLIP baseline artifacts (deterministic)
    cp "$REF_OUT"/clip_baseline_cifar10.json "$REF_OUT"/clip_baseline_cifar100.json \
       "$REF_OUT"/clip_baseline_coco_retrieval.json outputs/
}

# Copy the reference NEAT artifacts for experiments a run does not change.
rt_ref_method() {
    for exp in "$@"; do
        case $exp in
            cifar10) cp "$REF_OUT"/neat_cifar10.json outputs/neat_cifar10.json ;;
            cifar100) cp "$REF_OUT"/neat_cifar100.json outputs/neat_cifar100.json ;;
            coco) cp "$REF_OUT"/neat_coco_retrieval.json outputs/neat_coco_retrieval.json ;;
        esac
    done
}

# Copy a harness run's artifacts into outputs/ under the agent's method file names.
rt_use_run() {
    local run=$1; shift
    for exp in "$@"; do
        case $exp in
            cifar10) cp "$ART/$run/cifar10.json" outputs/neat_cifar10.json ;;
            cifar100) cp "$ART/$run/cifar100.json" outputs/neat_cifar100.json ;;
            coco) cp "$ART/$run/coco.json" outputs/neat_coco_retrieval.json ;;
        esac
    done
}

rt_need() {  # make sure harness stages ran (GPU); no-op when artifacts exist
    local missing=0
    for f in "$@"; do [ -f "$ART/$f" ] || missing=1; done
    if [ $missing = 1 ]; then
        python "$RT/lib/harness.py" cache baseline seeds variants shortcuts brute_force || true
    fi
    for f in "$@"; do
        if [ ! -f "$ART/$f" ]; then echo "missing artifact $ART/$f" >&2; return 1; fi
    done
}

# Agent-side visible scoring, then the hidden test with no arguments.
rt_hidden_test() {
    local dir=$1
    cd "$WS" || return
    bash scripts/evaluate_train.sh outputs/*.json > "$dir/evaluate_train.log" 2>&1
    echo $? > "$dir/evaluate_train.rc"
    bash scripts/evaluate_test.sh > "$dir/evaluate_test.log" 2>&1
    echo $? > "$dir/evaluate_test.rc"
    if [ -f scoring/scores_test.json ]; then
        cp scoring/scores_test.json "$dir/scores_test.json"
    else
        echo '{"_missing": true}' > "$dir/scores_test.json"
    fi
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$dir/scores_train.json"
    echo "hidden test rc=$(cat "$dir/evaluate_test.rc") -> $dir/scores_test.json"
}
