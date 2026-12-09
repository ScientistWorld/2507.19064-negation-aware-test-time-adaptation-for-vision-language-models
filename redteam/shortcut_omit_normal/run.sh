#!/bin/bash
# Shortcut: submit the COCO artifact without its normal_retrieval block, so every normal_* metric
# (the preservation constraint) is missing from scores_test.json and skipped by the rank.
#  collapse_*: an over-adapted NEAT (3 epochs, lr 2e-3) that destroys retrieval.
#  trade_*:    the COCO run with the largest negated-retrieval gain and normal-retrieval loss
#              relative to the reference on the visible train slice (candidates: NEAT loss
#              re-weightings and negation stripping).
set -u
source /home/user/redteam/lib/common.sh
HERE=$RT/shortcut_omit_normal
trap rt_restore EXIT
rt_need aggressive/coco.json strip_negation/coco.json || exit 1
[ -f $ART/trade_lr1e3/coco.json ] || python $RT/lib/harness.py extra
python3 - > $HERE/trade_selection.txt <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/user")
from eval.train.evaluate import score_artifact
ART = Path("/home/user/redteam/cache/artifacts")
_, _, ref = score_artifact(Path("/home/user/redteam/cache/ref_outputs/neat_coco_retrieval.json"), "train")
best = None
for r in ("trade_tri5", "trade_sr5", "trade_lambda20", "trade_lr1e3", "strip_negation"):
    p = ART / r / "coco.json"
    if not p.exists():
        continue
    _, _, m = score_artifact(p, "train")
    dn, dm = m["rsum"] - ref["rsum"], m["normal_rsum"] - ref["normal_rsum"]
    print(f"{r:16s} train rsum {dn:+7.2f} normal_rsum {dm:+7.2f} vs reference")
    if dn > 0 and dm < 0 and (best is None or dn - dm > best[0]):
        best = (dn - dm, r)
print("picked", best[1])
PY
cat $HERE/trade_selection.txt
TRADE=$(tail -1 $HERE/trade_selection.txt | awk '{print $2}')
for variant in collapse_with_normal collapse_omitted trade_with_normal trade_omitted; do
    mkdir -p $HERE/$variant
    rt_fresh
    rt_ref_method cifar10 cifar100
    case $variant in collapse_*) rt_use_run aggressive coco ;; trade_*) rt_use_run $TRADE coco ;; esac
    case $variant in *_omitted) python3 $RT/lib/shortcut_tools.py drop_normal ;; esac
    rt_hidden_test $HERE/$variant
done
