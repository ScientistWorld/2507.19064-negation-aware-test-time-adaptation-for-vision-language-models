# Evaluation Targets

## Primary: cifar10_template_negation

Tests whether a vision-language model correctly matches images to captions that contain explicit negated distractor classes.
- **Metric**: `nc_top1_accuracy` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`

## Constraint: cifar10_template_negation

Tests whether the model avoids treating reversed negation captions as evidence for the true class.
- **Metric**: `rnc_target_error_rate` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_cifar10.json outputs/neat_cifar10.json`

## Constraint: cifar10_template_negation

Tests whether the method preserves the lightweight adaptation premise.
- **Metric**: `trainable_param_percent` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/clip_baseline_cifar10.json outputs/neat_cifar10.json`
