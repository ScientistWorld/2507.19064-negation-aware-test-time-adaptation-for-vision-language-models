# Verification Report

## Initial Assessment

The workspace claimed `secondary_claims` in `MILESTONES.md` and already contained reproduced CIFAR-10, CIFAR-100, and full MS-COCO Retrieval-Neg artifacts. The claimed milestone is justified: the saved scores show the paper's method improves negated matching/retrieval over the frozen baseline while preserving the declared constraint metrics, and `python validate.py --compare` passes.

## Issues Found

- Minor: a few method-agnostic or method-safe documents used method-specific wording such as the method name or implementation-oriented phrases. This could unnecessarily reveal solution details to from-scratch scientist agents.
- Cosmetic: ignored generated files were present locally in root or cache locations (`__pycache__`, container build artifacts, and a core dump). They were not part of the tracked gym definition.

## Fixes Applied

- Reworded `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` so problem-facing documentation describes the task, constraints, and allowed research direction without exposing method internals.
- Removed ignored generated local artifacts.
- Verified all URLs in `scripts/download.sh` with `curl -I -L --max-time 15`; the CIFAR archives, COCO val2017 archive, NegBench CSVs, and HuggingFace model files resolved successfully.
- Re-ran `python validate.py --compare`; scoring, import separation, train/test split checks, no-`shared/` references in committed code, and method-key consistency all pass.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the packaged method and evaluate against the saved scores; from-scratch agents can use the method-agnostic problem, data, and evaluation interfaces without importing from `method/`. The scoring includes benefit and constraint metrics, avoids wall-clock metrics and paper-deviation metrics, and gives the primary COCO Retrieval-Neg experiment the largest weight.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduced COCO gains are below the paper's headline method result, but the full benchmark, baseline calibration, and constraint preservation are valid.
