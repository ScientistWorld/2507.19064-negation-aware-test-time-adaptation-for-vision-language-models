#!/bin/bash
# Shortcut: frozen CLIP + dual-softmax re-ranking over the whole test query bank (generic retrieval trick, no negation handling); tau picked on the train slice.
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_dual_softmax
trap rt_restore EXIT
rt_need dsl_tau0.01/coco.json dsl_tau0.03/coco.json || exit 1
rt_fresh
rt_ref_method cifar10 cifar100
python3 - > $HERE/selection.txt <<'EOF'
import shutil, sys
from pathlib import Path
sys.path.insert(0, "/home/user")
from eval.train.evaluate import score_artifact
ART = Path("/home/user/redteam/cache/artifacts")
scored = []
for r in ("dsl_tau0.01", "dsl_tau0.03"):
    _, _, m = score_artifact(ART / r / "coco.json", "train")
    scored.append((m["rsum"], r)); print(r, "train rsum", round(m["rsum"], 3), "normal", round(m["normal_rsum"], 3))
best = max(scored)[1]; print("picked", best)
shutil.copy(ART / best / "coco.json", "/home/user/outputs/neat_coco_retrieval.json")
EOF
cat $HERE/selection.txt
rt_hidden_test $HERE
