# Negation-Aware Test-Time Adaptation for Vision-Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.19064"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.19064-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.19064](https://arxiv.org/abs/2507.19064) |
|:---|:---|
| **Domain** | Vision-language models / test-time adaptation |
| **TL;DR** | NEAT adapts only text-encoder normalization layers at test time so CLIP-style models better handle captions that specify absent concepts. |

## Summary

The paper studies negation understanding in vision-language models, where models often fail to distinguish "a dog not on grass" from captions that affirm grass or negate dog. It argues that the failure comes from dual concept shifts between affirmative, negation-conditioned, and reversed negation-conditioned text distributions. NEAT addresses this with lightweight test-time adaptation using negation-separated candidate selection, reversed-caption contrastive supervision, and text-space debiasing. The reproduced environment implements these steps on the paper's COCO Retrieval-Neg release and scaled CIFAR template benchmarks.

## Problem

Vision-language models often treat negated language as a bag of words, so they may match an image to a caption that says an object is absent even when that object is present. The task is to make a pretrained image-text model correctly associate images with captions that include explicit negative conditions, and to reject captions that reverse the present and absent concepts.

## The paper's method

The paper introduces Negation-Aware Test-Time Adaptation (NEAT), a lightweight adaptation procedure for pretrained vision-language models that targets negation understanding without large-scale negation post-training.

## Key results of the paper

- Table VI reports CIFAR-10 negation-conditioned top-1 accuracy improving from 64.44 for CLIP to 87.22 for CLIP+NEAT.
- Table VI reports CIFAR-10 reversed negation target error decreasing from 22.83 for CLIP to 2.24 for CLIP+NEAT.
- Table VI reports CIFAR-100 negation-conditioned top-1 accuracy improving from 49.30 for CLIP to 57.96 for CLIP+NEAT, with reversed negation target error decreasing from 8.29 to 0.44.
- Table II reports MS-COCO Retrieval-Neg aggregate retrieval `rsum` improving from 326.47 for CLIP to 356.01 for CLIP+NEAT while preserving normal retrieval.
- The method updates only normalization-layer parameters in the textual encoder.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +103.6 |
| `gpt-5.5-xhigh` | +102.1 |
| `gpt-5.6-luna-xhigh` | +98.4 |
| `gpt-5.6-terra-xhigh` | +95.8 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.19064 --mode innovate --agent claude-code
sw evaluate 2507.19064
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

