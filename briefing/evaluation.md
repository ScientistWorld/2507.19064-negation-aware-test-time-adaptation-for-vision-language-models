# Evaluation

## Metrics

The CIFAR transfer metric is negation-conditioned top-1 accuracy: for each CIFAR image, candidate captions of the form "a photo of a [class] but not of a [distractor]" are scored and the predicted class is the highest-scoring caption. Higher is better.

The COCO retrieval metric is Recall@K for image-to-text and text-to-image retrieval on negated captions. The aggregate `rsum` is the sum of R@1, R@5, and R@10 in both retrieval directions. Higher is better.

The main constraint metric is reversed negation target error rate: for each image, reversed captions swap the true class and distractor; the error counts how often the model still predicts the true class under this semantically wrong caption family. Lower is better.

A resource constraint is the percent of model parameters updated during adaptation. Lower is better because the benchmark targets lightweight test-time adaptation rather than full post-training.

For COCO, ordinary non-negated retrieval is also measured as a preservation constraint. A method should improve negated retrieval without destroying normal image-caption matching.

## Baselines and Targets

The paper reports CIFAR-10 and CIFAR-100 template-transfer results for CLIP and CLIP+NEAT in Table VI. On CIFAR-10, CLIP reports 64.44 top-1 accuracy and CLIP+NEAT reports 87.22; reversed negation target error drops from 22.83 to 2.24. On CIFAR-100, CLIP reports 49.30 top-1 accuracy and CLIP+NEAT reports 57.96; reversed negation target error drops from 8.29 to 0.44.

The paper reports MS-COCO Retrieval-Neg results in Table II. CLIP reaches 326.47 retrieval `rsum` on negated captions, while CLIP+NEAT reaches 356.01. On normal retrieval, the corresponding `rsum` values are 359.54 and 364.45.

## Evaluation Protocol

Run `scripts/reproduce.sh` after `scripts/download.sh`. The default scaled benchmark evaluates the COCO retrieval-neg track; pass `cifar10` or `cifar100` as the third argument for the CIFAR template settings. `scripts/evaluate.sh` reads output artifacts from `outputs/` and writes `scoring/scores.json`; it does not import or execute the method implementation.
