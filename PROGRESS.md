# Progress

## What Works

Implemented the paper's NEAT losses for a scaled CIFAR-10 template negation benchmark: negation-separated entropy refinement, semantic reversion learning, and textual dual-concept debiasing while updating only CLIP text LayerNorm parameters.

The baseline and method scripts write JSON artifacts under `outputs/`, and `scripts/evaluate.sh` computes scores from those artifacts without importing `method/`.

## Results

Job `d44d8e9c-851` completed the full pipeline on 256 CIFAR-10 template-negation examples. Frozen CLIP scored 86.33% NC top-1 accuracy and 3.91% RNC target-error. CLIP+NEAT scored 86.72% NC top-1 accuracy and 3.52% RNC target-error while updating 25,600 of 151,277,313 parameters (0.0169%). This establishes `method_runs`; the next submitted job scales the same pipeline to 1,000 examples for a stronger `core_claim` check.

## Remaining

Run the submitted 1,000-example reproduction job. If NEAT consistently improves both NC top-1 and RNC target-error over frozen CLIP, update the milestone to `core_claim`.

## Issues

The inherited workspace had only stubs in `method/` and `eval/`, so no previous milestone could be trusted. The full paper benchmarks on MS-COCO/MSR-VTT/medical data are not implemented yet.

Job `7d987d60-54a` failed with `ModuleNotFoundError: No module named 'data'` from `baseline/clip_cifar.py`; the launch scripts now export the workspace root as `PYTHONPATH` and the main code directories have package markers.

Job `32cfdad5-376` failed with `AttributeError: 'BaseModelOutputWithPooling' object has no attribute 'norm'`; baseline and NEAT now explicitly call CLIP's vision/text encoders and projection layers instead of relying on version-sensitive `get_*_features` wrappers.

The successful 256-example smoke run improved both scored metrics, but the effect is too small to treat as a strong core-claim result. The next run uses 1,000 examples and the paper's batch size of 256.

## Deviations from Paper

The paper's main tables adapt on MS-COCO/MSR-VTT retrieval-neg data and evaluate multiple datasets. This reproduction starts with the paper's CIFAR-10 template negation transfer setting from Table VI because CIFAR-10 is available locally and supports a fast core-claim test.

The paper uses OpenAI CLIP ViT-B/32; this environment loads the equivalent HuggingFace `openai/clip-vit-base-patch32` checkpoint for portable offline execution.
