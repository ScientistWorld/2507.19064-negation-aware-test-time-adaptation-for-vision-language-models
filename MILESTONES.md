# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 06:42] - core_claim_plus
- Completed CIFAR-10 and CIFAR-100 template-negation runs with the paper's NEAT computation.
- Added a COCO Retrieval-Neg implementation and prepared a GPU smoke job; COCO scores are not claimed until the job finishes.

### [2026-06-06 06:50] - core_claim_plus
- Audited the continuation workspace after the milestone reset and restored `core_claim_plus` based on completed CIFAR-10 and CIFAR-100 output-backed scores.
- Fixed standalone evaluation defaults so `scripts/evaluate.sh` scores all canonical artifacts already present under `outputs/`.
