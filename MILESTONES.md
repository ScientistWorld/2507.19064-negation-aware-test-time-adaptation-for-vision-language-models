# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 05:27] - none
- Audited inherited workspace and found only stub method/evaluation files.
- Implemented NEAT for a scaled CIFAR-10 template negation benchmark.
- Prepared a compute job to run frozen CLIP and CLIP+NEAT end to end.

### [2026-06-06 05:48] - none
- Reviewed failed job `7d987d60-54a`; it stopped before scoring because direct baseline execution could not import the top-level `data` package.
- Fixed script import paths and prepared a smaller 256-example smoke reproduction job.

### [2026-06-06 05:55] - none
- Reviewed failed job `32cfdad5-376`; it loaded CLIP but failed when feature extraction returned pooled output objects instead of tensors.
- Replaced version-sensitive CLIP feature wrapper calls with explicit vision/text tower plus projection calls.

### [2026-06-06 06:03] - method_runs
- Job `d44d8e9c-851` completed end to end on 256 CIFAR-10 template-negation examples.
- Frozen CLIP scored 86.33% NC top-1 and 3.91% RNC target-error; CLIP+NEAT scored 86.72% NC top-1 and 3.52% RNC target-error with 0.0169% trainable parameters.
- Prepared a larger 1,000-example, two-epoch job before claiming `core_claim`.

### [2026-06-06 06:09] - core_claim
- Job `525705b8-541` completed the scaled 1,000-example, two-epoch reproduction.
- Frozen CLIP scored 86.60% NC top-1 and 3.20% RNC target-error; CLIP+NEAT scored 86.80% NC top-1 and 3.10% RNC target-error with 0.0169% trainable parameters.
- The method improves both the negation classification benefit metric and the reversed-negation constraint metric while keeping adaptation lightweight.

## Stop Justification
- Reached `core_claim` on the CIFAR-10 template-negation transfer setting from Table VI. Broader MS-COCO/MSR-VTT/CheXpert tables remain outside this compact reproduction.
