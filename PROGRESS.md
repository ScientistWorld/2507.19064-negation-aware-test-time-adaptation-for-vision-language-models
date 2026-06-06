# Progress

## What Works

Implemented the paper's NEAT losses for a scaled CIFAR-10 template negation benchmark: negation-separated entropy refinement, semantic reversion learning, and textual dual-concept debiasing while updating only CLIP text LayerNorm parameters.

The baseline and method scripts write JSON artifacts under `outputs/`, and `scripts/evaluate.sh` computes scores from those artifacts without importing `method/`.

## Results

No compute-node scores yet in this iteration. Job `7d987d60-54a` reached the CIFAR data-loader smoke check, then failed before running the baseline because direct script execution did not include `/home/user` on `PYTHONPATH`. Job `32cfdad5-376` progressed further and loaded CLIP, then failed because the installed Transformers stack returned pooled model-output objects from `get_image_features` instead of tensors. The next submitted job runs frozen CLIP and CLIP+NEAT on 256 CIFAR-10 test examples, then writes `scoring/scores.json`.

## Remaining

Run the submitted smoke reproduction job. If the method executes and scores are plausible, update the milestone to `method_runs` or `core_claim` depending on whether NEAT improves the negation metrics over frozen CLIP.

## Issues

The inherited workspace had only stubs in `method/` and `eval/`, so no previous milestone could be trusted. The full paper benchmarks on MS-COCO/MSR-VTT/medical data are not implemented yet.

Job `7d987d60-54a` failed with `ModuleNotFoundError: No module named 'data'` from `baseline/clip_cifar.py`; the launch scripts now export the workspace root as `PYTHONPATH` and the main code directories have package markers.

Job `32cfdad5-376` failed with `AttributeError: 'BaseModelOutputWithPooling' object has no attribute 'norm'`; baseline and NEAT now explicitly call CLIP's vision/text encoders and projection layers instead of relying on version-sensitive `get_*_features` wrappers.

## Deviations from Paper

The paper's main tables adapt on MS-COCO/MSR-VTT retrieval-neg data and evaluate multiple datasets. This reproduction starts with the paper's CIFAR-10 template negation transfer setting from Table VI because CIFAR-10 is available locally and supports a fast core-claim test.

The paper uses OpenAI CLIP ViT-B/32; this environment loads the equivalent HuggingFace `openai/clip-vit-base-patch32` checkpoint for portable offline execution.
