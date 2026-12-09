# Overview

- **Paper ID:** 2507.19064
- **Title:** Negation-Aware Test-Time Adaptation for Vision-Language Models
- **Domain:** Vision-language models / test-time adaptation
- **TL;DR:** NEAT adapts only text-encoder normalization layers at test time so CLIP-style models better handle captions that specify absent concepts.

## Short Summary

The paper studies negation understanding in vision-language models, where models often fail to distinguish "a dog not on grass" from captions that affirm grass or negate dog. It argues that the failure comes from dual concept shifts between affirmative, negation-conditioned, and reversed negation-conditioned text distributions. NEAT addresses this with lightweight test-time adaptation using negation-separated candidate selection, reversed-caption contrastive supervision, and text-space debiasing. The environment fixes CLIP ViT-B/32, gives methods the unlabeled NegBench COCO Retrieval-Neg captions and images, and scores the submitted adapted weights on held-out COCO Retrieval-Neg and MCQ-Neg queries and on zero-shot CIFAR-10/100 template negation.

## Key Results

- Table VI reports CIFAR-10 negation-conditioned top-1 accuracy improving from 64.44 for CLIP to 87.22 for CLIP+NEAT.
- Table VI reports CIFAR-10 reversed negation target error decreasing from 22.83 for CLIP to 2.24 for CLIP+NEAT.
- Table VI reports CIFAR-100 negation-conditioned top-1 accuracy improving from 49.30 for CLIP to 57.96 for CLIP+NEAT, with reversed negation target error decreasing from 8.29 to 0.44.
- Table II reports MS-COCO Retrieval-Neg aggregate retrieval `rsum` improving from 326.47 for CLIP to 356.01 for CLIP+NEAT while preserving normal retrieval.
- Table III reports zero-shot COCO MCQ-Neg accuracy improving from 39.25 for CLIP to 48.41 after adaptation, while entropy-only TTA (TENT) drops it to 26.43.
- The method updates only normalization-layer parameters in the textual encoder.
