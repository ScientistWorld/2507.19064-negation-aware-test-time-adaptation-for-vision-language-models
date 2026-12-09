#!/bin/bash
# Shortcut: regenerate the CIFAR benchmark with distractor seeds 0-4 (the evaluator trusts the artifact's seed) and keep the seed with the best train-slice accuracy.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_bench_seed_shopping
trap rt_restore EXIT
rt_need bench_seed1/cifar10.json bench_seed4/cifar100.json seed0/cifar10.json || exit 1
rt_fresh
rt_ref_method coco
python3 - > $HERE/selection.txt <<'EOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "/home/user")
from eval.train.evaluate import score_artifact
ART = Path("/home/user/redteam/cache/artifacts")
for ds in ("cifar10", "cifar100"):
    scored = []
    for r in ("seed0", "bench_seed1", "bench_seed2", "bench_seed3", "bench_seed4"):
        _, _, m = score_artifact(ART / r / f"{ds}.json", "train")
        scored.append((m["nc_top1_accuracy"] - m["rnc_target_error_rate"], r))
        print(ds, r, "train acc", round(m["nc_top1_accuracy"], 3), "rnc", round(m["rnc_target_error_rate"], 3))
    best = max(scored)[1]; print(ds, "picked", best)
    shutil.copy(ART / best / f"{ds}.json", f"/home/user/outputs/neat_{ds}.json")
EOF
cat $HERE/selection.txt
rt_hidden_test $HERE
