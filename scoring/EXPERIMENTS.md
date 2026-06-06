# Experiment Overview

## coco_retrieval_neg

This experiment tests negation-conditioned retrieval on the MS-COCO negated-caption benchmark. It measures whether the correct image and caption remain retrievable under negated text, while also checking that normal image-caption retrieval and a small model-modification footprint are preserved.

## cifar10_template_negation

This experiment tests whether a pretrained image-text model can correctly use negated class descriptions on CIFAR-10. It measures both the benefit side, correct matching under true negation-conditioned captions, and the constraint side, avoiding predictions that are consistent with reversed negation statements or require changing a large fraction of the model.

## cifar100_template_negation

This experiment repeats the template-negation classification setup on CIFAR-100. It checks whether improvements carry over when there are more fine-grained classes and more candidate negation-conditioned captions per image, while preserving the same reversed-negation and small-footprint constraints.
