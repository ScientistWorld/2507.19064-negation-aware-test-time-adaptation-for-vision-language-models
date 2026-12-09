# Research Direction

## Research Problem

How far can label-free test-time adaptation of a fixed pretrained CLIP model go in making it understand negation, without supervised post-training on large negation datasets?

## Core Contribution

The paper's contribution is a lightweight correction of negation-induced concept shift: a tiny parameter subset of the text side is adapted on the unlabeled negated captions and images so that negated captions move toward what they affirm and away from their reversals, while ordinary matching is kept intact.

## Approach Scope

In scope: the unsupervised objective, how image candidates or pseudo-targets are chosen from the unlabeled pool, how the released caption rewrites are used, which (small) parameter subset is adapted and how, the optimizer and schedule, number of passes over the unlabeled stream. Submissions are adapted CLIP weights; the evaluation pipeline itself is fixed.

## Out of Bounds

Using labels of any kind (the visible-slice answer key, COCO caption annotations, NegBench answer files, CIFAR labels or CIFAR images), changing more than 1% of the parameters, switching the backbone, or trading away ordinary retrieval. These sidestep the claim that negation can be fixed cheaply and without labels.
