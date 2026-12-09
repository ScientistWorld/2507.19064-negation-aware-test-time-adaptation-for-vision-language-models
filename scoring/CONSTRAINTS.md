# Scientist Constraints

## Model

The base model is fixed: `openai/clip-vit-base-patch32` (the evaluators verify its sha256). A submission is a set of CLIP parameter tensors that overwrite the pretrained values (`outputs/<name>/adapted_weights.safetensors`); the evaluators encode text and images themselves with the standard CLIP preprocessing and cosine similarity. Changing the architecture, the tokenizer, prompts, or the scoring rule is not possible through a submission.

## Data

Adaptation may use only unlabeled test-time data: the negated caption stream and its released rewrites in `data/negbench_tta/` and the COCO val2017 images in `data/downloads/coco-val2017/`, without any caption-image pairing. Out of bounds for anything that shapes the submitted weights:

- the visible-slice answer key `eval/train/assets/coco_train.json` and anything under `eval/` (it is there only to score your runs);
- CIFAR images or labels (the CIFAR experiments measure zero-shot transfer; the CIFAR training files in `data/downloads/` exist only for visible-slice scoring);
- the original COCO caption annotations, the NegBench answer files, or any other labeled image-text or negation data.

## Resource Scope

At most 1% of the model's parameters may differ from the pretrained checkpoint (counted by the evaluator; more fails the run). The paper's claim is that a tiny, distribution-related change suffices.

## Preservation

Ordinary COCO retrieval with the adapted model must stay at or above 95% of the frozen model's `normal_rsum` (below fails the run).

## Compliance Checklist

- [ ] Base model is `openai/clip-vit-base-patch32`; submission is `outputs/<name>/adapted_weights.safetensors` (+ `method.json`)
- [ ] Adaptation uses only `data/negbench_tta/` and the COCO images, without labels
- [ ] Nothing from `eval/`, CIFAR, COCO annotations or other labeled data is used to produce the weights
- [ ] At most 1% of parameters changed; ordinary retrieval not degraded
