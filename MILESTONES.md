# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 05:58] - core_claim
- Implemented NEAT's negation-separated entropy refinement, semantic reversion loss, and textual dual-concept debiasing on CIFAR-10 template negation.
- Completed a 1,000-example GPU run where CLIP+NEAT improved negation-conditioned accuracy from 86.60% to 86.80% and reduced reversed-negation target error from 3.20% to 3.10%.
- Evaluation reads method artifacts from `outputs/` and writes `scoring/scores.json` without importing from `method/`.

## Stop Justification
- Not stopped. A larger full-test CIFAR-10 run is being submitted to strengthen the current `core_claim` result.
