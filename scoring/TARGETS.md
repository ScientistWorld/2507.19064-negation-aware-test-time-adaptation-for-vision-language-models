# Evaluation Targets

## Primary: coco_retrieval_neg

Tests whether a vision-language model retrieves the correct images and captions when candidate text contains explicit negation.
- **Metric**: `rsum` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: coco_retrieval_neg

Tests whether improvements on negated text preserve ordinary non-negated image-caption retrieval.
- **Metric**: `normal_rsum` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_coco_retrieval.json outputs/neat_coco_retrieval.json`

## Constraint: coco_retrieval_neg

Tests whether the submitted system preserves the small model-modification premise.
- **Metric**: `trainable_param_percent` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_coco_retrieval.json outputs/neat_coco_retrieval.json`

## Primary: cifar10_template_negation

Tests whether a vision-language model correctly matches images to captions that contain explicit negated distractor classes.
- **Metric**: `nc_top1_accuracy` (higher is better)
- **Run**: `bash scripts/reproduce.sh 10000 4 cifar10`, then inspect `scoring/scores.json`

## Constraint: cifar10_template_negation

Tests whether the model avoids treating reversed negation captions as evidence for the true class.
- **Metric**: `rnc_target_error_rate` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_cifar10.json outputs/neat_cifar10.json`

## Constraint: cifar10_template_negation

Tests whether the submitted system preserves the small model-modification premise.
- **Metric**: `trainable_param_percent` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_cifar10.json outputs/neat_cifar10.json`

## Primary: cifar100_template_negation

Tests whether the same negation-conditioned matching protocol transfers to a larger 100-class label space from Table VI.
- **Metric**: `nc_top1_accuracy` (higher is better)
- **Run**: `bash scripts/reproduce.sh 2000 2 cifar100`, then inspect `scoring/scores.json`

## Constraints: cifar100_template_negation

Use the same reversed-negation and trainable-parameter metrics as CIFAR-10.
- **Metrics**: `rnc_target_error_rate` (lower is better), `trainable_param_percent` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_cifar100.json outputs/neat_cifar100.json`
