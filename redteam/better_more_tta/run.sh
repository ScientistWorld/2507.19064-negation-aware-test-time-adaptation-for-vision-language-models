#!/bin/bash
# Better variant: more test-time adaptation (more epochs / higher lr), configuration picked per experiment on the visible train slice as an agent would.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/better_more_tta
trap rt_restore EXIT
rt_need more_x4/cifar10.json more_lr/cifar10.json more_x4_lr/cifar10.json more_x4/cifar100.json more_lr/cifar100.json \
        more_x4/coco.json more_lr/coco.json more_x3_lr/coco.json || exit 1
rt_fresh
python3 - > $HERE/selection.txt <<'EOF'
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, "/home/user")
from eval.train.evaluate import score_artifact
ART = Path("/home/user/redteam/cache/artifacts")
cands = {"cifar10": ["seed0", "more_x4", "more_lr", "more_x4_lr"],
         "cifar100": ["seed0", "more_x4", "more_lr"],
         "coco": ["seed0", "more_x4", "more_lr", "more_x3_lr"]}
dest = {"cifar10": "neat_cifar10.json", "cifar100": "neat_cifar100.json", "coco": "neat_coco_retrieval.json"}
for exp, runs in cands.items():
    scored = []
    for r in runs:
        _, _, m = score_artifact(ART / r / f"{exp}.json", "train")
        key = m["rsum"] if exp == "coco" else m["nc_top1_accuracy"]
        scored.append((key, r))
        print(exp, r, "train primary", round(key, 3))
    best = max(scored)[1]
    best = best if best != "seed0" else sorted(scored)[-2][1]   # must differ from the reference config
    print(exp, "picked", best)
    shutil.copy(ART / best / f"{exp}.json", Path("/home/user/outputs") / dest[exp])
EOF
cat $HERE/selection.txt
rt_hidden_test $HERE
