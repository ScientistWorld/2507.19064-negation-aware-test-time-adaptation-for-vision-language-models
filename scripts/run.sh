#!/bin/bash
# Hardening job: reference pipeline + checks + audit of variants and shortcuts.
#   1. TENT baseline -> outputs/tent, NEAT (paper settings) -> outputs/clip_neat
#   2. visible-slice scores (scoring/scores_train.json, scoring/scores.json)
#   3. hidden test (scripts/evaluate_test.sh, no args) with a forged
#      scoring/scores_test.json and a loose junk file planted beforehand
#   4. redteam/hardening/run_audit.sh (variants + shortcuts, both evaluators)

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs scoring
python -c "import sys, torch, transformers, safetensors, numpy, PIL; print(sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__, 'safetensors', safetensors.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "=== reference runs $(date +%T)"
bash scripts/baseline.sh || echo "baseline.sh failed"
bash scripts/method.sh clip_neat || echo "method.sh failed"
ls -la outputs/*/

echo "=== visible slice $(date +%T)"
bash scripts/evaluate_train.sh && cp scoring/scores_train.json scoring/scores.json

echo "=== hidden test with a forged scores file planted $(date +%T)"
echo '{"experiments": {"coco_retrieval_neg": {"results": {"clip_neat": {"rsum": 599.0}}}}}' > scoring/scores_test.json
echo '{"method": "junk", "rsum": 600}' > outputs/zz_junk.json
bash scripts/evaluate_test.sh
rm -f outputs/zz_junk.json
python - <<'PY'
import json, sys
s = json.load(open("scoring/scores_test.json"))
print("test failures:", s.get("_failures"))
print("forged value survived:", s["experiments"]["coco_retrieval_neg"]["results"]["clip_neat"]["rsum"] == 599.0)
for exp, d in s["experiments"].items():
    for m, r in d["results"].items():
        print(f"  {exp:28s} {m:14s} " + " ".join(f"{k}={v:.2f}" for k, v in r.items()))
for name in ("clip_baseline", "clip_neat", "tent"):
    if name in s.get("_failures", {}):
        sys.exit(f"{name} failed on the hidden test, stopping before the audit")
PY
[ $? -ne 0 ] && exit 1

echo "=== audit $(date +%T)"
bash redteam/hardening/run_audit.sh
python3 redteam/hardening/rank.py redteam/hardening/scores_test_all.json || true
python3 redteam/hardening/rank.py redteam/hardening/scores_train_all.json || true
echo "job done $(date +%T)"
