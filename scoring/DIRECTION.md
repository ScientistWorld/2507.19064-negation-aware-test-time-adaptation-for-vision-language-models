# Research Direction

## Research Problem

This benchmark asks how to improve negation understanding in pretrained vision-language models without full supervised post-training. The scientific question is whether a model can better distinguish present and absent concepts in text-image matching under negated captions.

## Core Contribution

The paper's contribution is lightweight correction of negation-induced concept shift. Future improvements should stay within small-footprint adaptation or inference-time adjustment of an existing CLIP-style model for negation understanding.

## Approach Scope

In-scope work may change the system's inference-time reasoning, text/query handling, update rule, optimized parameter subset, or unlabeled input usage. The approach should still operate on the same base vision-language model and target negation-conditioned matching or retrieval.

## Out of Bounds

Training a new classifier directly on CIFAR labels, switching to a larger or different foundation model, using external labeled negation data, dropping normal-retrieval preservation, or replacing the problem with a generic supervised image classifier is out of bounds. Those changes sidestep the benchmark's claim about lightweight negation improvement.
