# Evaluation

## Metrics

The main metric is negation-conditioned top-1 accuracy: for each CIFAR image, candidate captions of the form "a photo of a [class] but not of a [distractor]" are scored and the predicted class is the highest-scoring caption. Higher is better.

The main constraint metric is reversed negation target error rate: for each image, reversed captions swap the true class and distractor; the error counts how often the model still predicts the true class under this semantically wrong caption family. Lower is better.

A resource constraint is the percent of model parameters updated during adaptation. Lower is better because the benchmark targets lightweight test-time adaptation rather than full post-training.

## Baselines and Targets

The paper reports CIFAR-10 and CIFAR-100 template-transfer results for CLIP and CLIP+NEAT in Table VI. On CIFAR-10, CLIP reports 64.44 top-1 accuracy and CLIP+NEAT reports 87.22; reversed negation target error drops from 22.83 to 2.24. On CIFAR-100, CLIP reports 49.30 top-1 accuracy and CLIP+NEAT reports 57.96; reversed negation target error drops from 8.29 to 0.44.

## Evaluation Protocol

Run `scripts/reproduce.sh` after `scripts/download.sh`. The default scaled benchmark evaluates CIFAR-10 with a fixed random seed for distractor class selection; pass `cifar100` as the third argument for the CIFAR-100 setting. `scripts/evaluate.sh` reads output artifacts from `outputs/` and writes `scoring/scores.json`; it does not import or execute the method implementation.
