# Evaluation

All numbers are computed by the evaluators from the submitted weights (see `briefing/problem.md`). The frozen pretrained model is always scored as `clip_baseline`.

## Slices

COCO val2017 images are split by a hash of the file name: about one image in five is visible, four in five are hidden. Retrieval galleries are always the full 5,000 images and the full 25,014 captions (the setting of the paper); only the queries differ by slice.

- **Visible slice** (`scripts/evaluate_train.sh` -> `scoring/scores_train.json`, `scripts/evaluate.sh` -> `scoring/scores.json`): queries from the 1,023 visible COCO images (5,118 negated / 5,118 ordinary caption queries, 1,023 image queries, 1,230 MCQ questions); CIFAR-10 `data_batch_1` and the first 10,000 CIFAR-100 training images.
- **Hidden test** (`scripts/evaluate_test.sh` -> `scoring/scores_test.json`): queries from the other 3,977 images (19,896 / 19,896 / 3,977 / 4,684), and the full CIFAR-10 and CIFAR-100 test sets. The answer keys and CIFAR test files live only under `eval/test/`.

## Experiments and metrics

- `coco_retrieval_neg` (weight 0.35): NegBench COCO Retrieval-Neg. Image-to-text and text-to-image R@1/5/10 on negated captions; `rsum` (primary) is their sum. Constraint metrics: `normal_rsum`, the same rsum on the ordinary COCO captions with the same adapted model, and `trainable_param_percent`, the percentage of model parameters whose value differs from the pretrained checkpoint.
- `coco_mcq_neg` (weight 0.35): NegBench COCO MCQ-Neg, zero-shot. For each image pick the best of 4 captions (option order fixed and shuffled); `mcq_accuracy` (primary) and accuracy by the type of the correct answer: affirmed, negated, hybrid.
- `cifar10_template_negation`, `cifar100_template_negation` (weight 0.15 each): zero-shot transfer. For each test image and each class c, one other class d is drawn at random (fixed seed, independent of the label) and the prompt is "a photo of the c but not of the d"; the predicted class is the best-matching prompt. `nc_top1_accuracy` (primary) is the accuracy of that prediction. `rnc_target_error_rate` (lower is better) is how often the reversed prompts "a photo of the d but not of the c" still select the image's true class.

## Failed runs

A run fails when its weights file is missing or unreadable, names a tensor that is not a CLIP parameter, has a wrong shape, a non-float or non-finite value, changes more than 1% of the parameters, or gives ordinary-retrieval `normal_rsum` below 95% of the frozen model's. A failed run gets the worst value of every metric of every experiment (0 for accuracies, recalls and rsums; 100 for `rnc_target_error_rate` and `trainable_param_percent`) and is listed under `_failures`. If no method is on disk a `no_submission` entry is written; if the evaluator itself dies, every method on disk gets worst values.

## Baselines and Targets (paper, CLIP ViT-B/32, whole COCO val set)

- Retrieval-Neg rsum: frozen CLIP 326.47, the paper's method 356.01 (Table II); ordinary retrieval rsum 359.54 -> 364.45. TENT-style entropy TTA 330.48 (Table III).
- MCQ-Neg total accuracy: frozen 39.25, the paper's method 48.41, TENT 26.43 (Table III).
- CIFAR-10 NC accuracy 64.44 -> 87.22, RNC error 22.83 -> 2.24; CIFAR-100 NC 49.30 -> 57.96, RNC 8.29 -> 0.44 (Table VI; the paper's exact template and distractor sampling are not published, so absolute CIFAR values differ here).

## Protocol

`bash scripts/download.sh`, then `bash scripts/reproduce.sh` (TENT baseline -> `outputs/tent/`, the paper's method -> `outputs/clip_neat/`, visible-slice scores). `scripts/evaluate.sh` / `scripts/evaluate_train.sh` score every `outputs/<name>/` on the visible slice; `scripts/evaluate_test.sh` (no arguments) scores every method on the hidden test. Scoring never imports `method/`.
