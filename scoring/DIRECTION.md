# Research Direction

## Research Problem

This benchmark asks how to improve negation understanding in pretrained vision-language models without full supervised post-training. The scientific question is whether a model can better distinguish present and absent concepts in text-image matching under negated captions.

## Core Contribution

The paper's contribution is test-time adaptation for negation-induced concept shift. Future improvements should stay within lightweight adaptation or inference-time adjustment of an existing CLIP-style model for negation understanding.

## Approach Scope

In-scope work may change the adaptation loss, candidate selection strategy, prompt decomposition, optimizer, parameter subset, or unlabeled batch construction. The approach should still operate on the same base vision-language model and target negation-conditioned matching or retrieval.

## Out of Bounds

Training a new classifier directly on CIFAR labels, switching to a larger or different foundation model, using external labeled negation data, dropping normal-retrieval preservation, or replacing the problem with a generic supervised image classifier is out of bounds. Those changes sidestep the paper's claim about lightweight test-time adaptation for negation.
