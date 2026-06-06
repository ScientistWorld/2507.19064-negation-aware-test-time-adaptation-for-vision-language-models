# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 05:58] - core_claim
- Implemented NEAT's negation-separated entropy refinement, semantic reversion loss, and textual dual-concept debiasing on CIFAR-10 template negation.
- Completed a 1,000-example GPU run where CLIP+NEAT improved negation-conditioned accuracy from 86.60% to 86.80% and reduced reversed-negation target error from 3.20% to 3.10%.
- Evaluation reads method artifacts from `outputs/` and writes `scoring/scores.json` without importing from `method/`.

### [2026-06-06 06:05] - core_claim
- Completed the full 10,000-example CIFAR-10 test split.
- CLIP+NEAT improved negation-conditioned accuracy from 85.85% to 86.74% and reduced reversed-negation target error from 3.10% to 2.31%.
- Added CIFAR-100 as a second Table VI setting for the next `core_claim_plus` job.

### [2026-06-06 06:12] - core_claim
- CIFAR-100 default NEAT run completed on 2,000 examples but did not improve the primary metric.
- Kept milestone at `core_claim` and prepared a CIFAR-100 NEAT hyperparameter sweep using the same paper losses.

## Stop Justification
- Not stopped. A CIFAR-100 hyperparameter sweep is being submitted to test whether a second Table VI setting can support `core_claim_plus`.
