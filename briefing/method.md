# Paper's Method

## Key Contribution

The paper introduces Negation-Aware Test-Time Adaptation (NEAT), a lightweight adaptation procedure for pretrained vision-language models that targets negation understanding without large-scale negation post-training.

## Approach

NEAT updates only normalization-layer parameters in the text encoder during inference. It decomposes each negated caption into an affirmative positive component and an affirmative negative component, uses those components to refine visual candidate selection, trains on reversed negation captions as hard negative semantics, and directly reduces the text embedding gap between negation-conditioned captions and their affirmative counterparts while separating reversed captions.

The reproduced implementation (`method/neat.py`) follows the authors' released code: the LayerNorms inside the 12 text-transformer blocks are adapted (24,576 parameters) with AdamW (lr 2e-4, weight decay 1e-3), batches of 256 captions with 3 gradient steps each, one pass over the unlabeled COCO Retrieval-Neg stream; candidate images are chosen by the negation-separated score (alpha 1); loss = refined entropy (tau1 0.03) + semantics reversion (tau2 0.07) + textual dual-concept debiasing (lambda 5). The adapted model is then evaluated offline on retrieval and, zero-shot, on MCQ-Neg and CIFAR template negation.

## Main Claims

Primary claim: lightweight test-time adaptation improves negation-conditioned vision-language matching and classification compared with frozen CLIP.

Constraint claim: the improvement is achieved by updating a tiny fraction of model parameters, rather than full post-training on millions of negation examples.

Secondary claim: reducing false consistency with reversed negation captions is important for generalizable negation understanding.
