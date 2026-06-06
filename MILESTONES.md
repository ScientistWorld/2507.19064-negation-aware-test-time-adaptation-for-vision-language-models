# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-06 06:42] - core_claim_plus
- Completed CIFAR-10 and CIFAR-100 template-negation runs with the paper's NEAT computation.
- Added a COCO Retrieval-Neg implementation and prepared a GPU smoke job; COCO scores are not claimed until the job finishes.

### [2026-06-06 06:50] - core_claim_plus
- Audited the continuation workspace after the milestone reset and restored `core_claim_plus` based on completed CIFAR-10 and CIFAR-100 output-backed scores.
- Fixed standalone evaluation defaults so `scripts/evaluate.sh` scores all canonical artifacts already present under `outputs/`.

### [2026-06-06 06:59] - secondary_claims
- Job `87efcb0d-8ee` completed a 500-image COCO Retrieval-Neg smoke run.
- CLIP+NEAT improved COCO negated retrieval `rsum` from 481.79 to 483.31 and preserved normal retrieval (`normal_rsum` 502.66 to 502.78).
- Fixed COCO image-to-text target mapping for variable caption counts before scaling to the full 5,000-image CSV.
