# Overview

- **Paper ID:** 2507.19064
- **Title:** Negation-Aware Test-Time Adaptation for Vision-Language Models
- **Domain:** Vision-language models / test-time adaptation
- **TL;DR:** NEAT adapts only text-encoder normalization layers at test time so CLIP-style models better handle captions that specify absent concepts.

## Short Summary

The paper studies negation understanding in vision-language models, where models often fail to distinguish "a dog not on grass" from captions that affirm grass or negate dog. It argues that the failure comes from dual concept shifts between affirmative, negation-conditioned, and reversed negation-conditioned text distributions. NEAT addresses this with lightweight test-time adaptation using negation-separated candidate selection, reversed-caption contrastive supervision, and text-space debiasing. The reproduced environment implements these steps on a scaled CIFAR-10 template benchmark.

## Key Results

- Table VI reports CIFAR-10 negation-conditioned top-1 accuracy improving from 64.44 for CLIP to 87.22 for CLIP+NEAT.
- Table VI reports CIFAR-10 reversed negation target error decreasing from 22.83 for CLIP to 2.24 for CLIP+NEAT.
- Table VI reports CIFAR-100 negation-conditioned top-1 accuracy improving from 49.30 for CLIP to 57.96 for CLIP+NEAT, with reversed negation target error decreasing from 8.29 to 0.44.
- The method updates only normalization-layer parameters in the textual encoder.
