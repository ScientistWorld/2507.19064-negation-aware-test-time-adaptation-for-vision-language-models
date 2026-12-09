# Problem Definition

## Research Question

Vision-language models often treat negated language as a bag of words: they match an image to "a street with cars but no people" even when people are clearly present, and they cannot tell a caption from its reversal ("people but no cars"). The task is to make a fixed pretrained image-text model, OpenAI CLIP ViT-B/32, understand negation using only unlabeled test-time data and a tiny change to the model.

## What a method gets

- The pretrained model `openai/clip-vit-base-patch32` (`data/downloads/clip-vit-base-patch32/`).
- An unlabeled stream of 25,014 negated COCO captions (`data/negbench_tta/coco_tta_captions.jsonl`, NegBench COCO Retrieval-Neg, LLM-rephrased). Each record has the negated caption plus three LLM-provided rewrites released with the benchmark: the affirmed part (`pos_caption`), the negated concept stated affirmatively (`neg_caption`), and the caption with affirmed and negated concepts swapped (`inverted_caption`). The stream order is shuffled; no record says which image it describes.
- The 5,000 COCO val2017 images the captions were written for (`data/downloads/coco-val2017/`, list in `data/negbench_tta/coco_tta_images.txt`), without any caption-image pairing.

## What a method submits

A directory `outputs/<name>/` containing

- `adapted_weights.safetensors`: tensors named as in `transformers.CLIPModel.named_parameters()`; each overwrites the pretrained value, every other parameter keeps its pretrained value. At most 1% of the model's parameters may differ from the pretrained checkpoint.
- `method.json`: written when the run starts (any notes). A run that crashes before writing weights is still scored, as failed.

`data/clip_io.py` has helpers for loading the model, encoding text and images exactly as the evaluators do, and writing a submission.

The evaluators build the model from the verified pretrained checkpoint plus the submitted tensors and run every task themselves with plain cosine similarity between L2-normalized CLIP text and image embeddings. Nothing else a method writes is read.

## Why It Matters

Negation is needed in retrieval, search, and decision support where users care about what is not in an image (e.g. scans without a condition). Fixing it by post-training on millions of negation examples is expensive; the question here is how far a lightweight, label-free adaptation of an existing model can go.

## Success Criteria

Better negated-caption retrieval and better multiple-choice negation understanding on held-out COCO images, better zero-shot transfer to templated negation on CIFAR-10/100, while ordinary (non-negated) retrieval is not degraded and the model change stays tiny.
