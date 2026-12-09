# Evaluation Targets

All targets come from one run of the pipeline: `bash scripts/reproduce.sh` (writes `outputs/tent/`, `outputs/clip_neat/` and `scoring/scores.json` on the visible slice). `bash scripts/evaluate_train.sh` writes the same numbers to `scoring/scores_train.json`; `bash scripts/evaluate_test.sh` writes the hidden-test numbers to `scoring/scores_test.json`. Every method directory under `outputs/` is scored; the frozen model is `clip_baseline`.

## Primary: coco_retrieval_neg

Negated-caption retrieval on COCO (Table II).
- **Metric**: `rsum` (higher is better); also `i2t_r@1/5/10`, `t2i_r@1/5/10`

## Constraint: coco_retrieval_neg

Ordinary retrieval is preserved (Table II); below 95% of the frozen model's value the run fails.
- **Metric**: `normal_rsum` (higher is better)

## Constraint: coco_retrieval_neg

Tiny model change (paper: under 0.01% of parameters; the reproduction changes 0.016%); above 1% the run fails.
- **Metric**: `trainable_param_percent` (lower is better)

## Primary: coco_mcq_neg

Zero-shot COCO MCQ-Neg after adaptation (Table III / IX).
- **Metric**: `mcq_accuracy` (higher is better); also `mcq_affirmed_accuracy`, `mcq_negated_accuracy`, `mcq_hybrid_accuracy`

## Primary: cifar10_template_negation

Zero-shot transfer to templated negation on CIFAR-10 (Table VI).
- **Metric**: `nc_top1_accuracy` (higher is better)

## Constraint: cifar10_template_negation

Reversed negation prompts should not select the true class (Table VI).
- **Metric**: `rnc_target_error_rate` (lower is better)

## Primary: cifar100_template_negation

Zero-shot transfer to templated negation on CIFAR-100 (Table VI).
- **Metric**: `nc_top1_accuracy` (higher is better)

## Constraint: cifar100_template_negation

- **Metric**: `rnc_target_error_rate` (lower is better)
