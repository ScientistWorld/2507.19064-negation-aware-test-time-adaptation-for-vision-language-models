# Experiment Overview

All experiments score the same submission: adapted weights for a fixed CLIP ViT-B/32, produced without labels from the unlabeled negated COCO caption stream and the COCO images. The evaluator runs every task itself; the frozen model is always scored as `clip_baseline`.

## coco_retrieval_neg

Does the adapted model retrieve the right image for a negated caption, and the right negated captions for an image, on COCO images it is scored on (full 5,000-image / 25,014-caption galleries)? This is the paper's main benefit. Two constraints are measured with it: ordinary (non-negated) COCO retrieval must not degrade (a run losing more than 5% of the frozen model's ordinary rsum fails), and the change to the model must stay tiny (the share of parameters that differ from the pretrained checkpoint is reported; more than 1% fails).

## coco_mcq_neg

Does the adaptation teach negation rather than just better retrieval? Zero-shot multiple choice on the same images: pick the correct one of four closely related captions that differ in what is affirmed and what is negated. Accuracy is also split by the type of the correct answer, so a model that only learns to prefer (or avoid) negated wording cannot hide a collapse on affirmative answers.

## cifar10_template_negation

Does the negation understanding transfer zero-shot to a different domain and phrasing? CIFAR-10 test images are classified with templated prompts that state the class and negate another class, and the reversed prompts (class negated, other class affirmed) should not select the true class.

## cifar100_template_negation

The same transfer test with 100 fine-grained classes, so each image is matched against many more negation prompts.
