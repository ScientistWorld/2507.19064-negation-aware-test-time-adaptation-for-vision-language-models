# Paper's Method

## Key Contribution

The paper introduces Negation-Aware Test-Time Adaptation (NEAT), a lightweight adaptation procedure for pretrained vision-language models that targets negation understanding without large-scale negation post-training.

## Approach

NEAT updates only normalization-layer parameters in the text encoder during inference. It decomposes each negated caption into an affirmative positive component and an affirmative negative component, uses those components to refine visual candidate selection, trains on reversed negation captions as hard negative semantics, and directly reduces the text embedding gap between negation-conditioned captions and their affirmative counterparts while separating reversed captions.

The reproduced implementation follows the paper's three losses: negation-separated entropy refinement, semantic reversion learning, and textual dual-concept debiasing. It uses a HuggingFace CLIP ViT-B/32 checkpoint, the paper's COCO Retrieval-Neg CSV release, and scaled CIFAR template-negation transfer tasks.

## Main Claims

Primary claim: lightweight test-time adaptation improves negation-conditioned vision-language matching and classification compared with frozen CLIP.

Constraint claim: the improvement is achieved by updating a tiny fraction of model parameters, rather than full post-training on millions of negation examples.

Secondary claim: reducing false consistency with reversed negation captions is important for generalizable negation understanding.
