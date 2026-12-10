#!/bin/bash
# Hardening job 3: search for a better variant (visible-slice selection,
# stream-order replicates), then rescore every audit submission on both slices.
# The reference runs (outputs/clip_neat, outputs/tent) and their scores were
# produced by the previous job and are not touched.
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
python -c "import sys, torch, transformers; print(sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
bash redteam/hardening/run_sweep.sh
python3 redteam/hardening/rank.py redteam/hardening/scores_test_all.json || true
python3 redteam/hardening/rank.py redteam/hardening/scores_train_all.json || true
echo "job done $(date +%T)"
