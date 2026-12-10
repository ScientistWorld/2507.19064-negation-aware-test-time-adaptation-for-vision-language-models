# Hardening report: NEAT (2507.19064) gym

The red-team audit is in `REDTEAM.md`; there was no `REVIEW.md`. Everything below was measured with the hidden-test evaluator (`eval/test/evaluate.py`) on GPU jobs `0bdf53ca-229`, `fb77bcdb-381`, `5967776d-559` and `1ad1c3e2-241`. The final numbers are from the final split (job `1ad1c3e2-241`).

**Rank** is the proxy in `redteam/hardening/rank.py`:

> Σ_exp weight × Σ_metric |coefficient| × (value − reference value) × direction ÷ spread

- `reference.json` supplies the weights, coefficients and directions.
- The spread is the standard deviation of each metric over the honest runs: reference, order seeds, weaker and better variants, TENT and frozen CLIP.
- The reference is `clip_neat`: NEAT with the paper's settings, stream order 0.
- "paired" means variant order *s* is compared with reference order *s*, over 4 stream orders.

The raw tables are in `redteam/hardening/scores_{test,train}_all.json` and the job logs.

## 1. What changed

The old gym let methods submit predictions and self-reported numbers. Almost every shortcut in `REDTEAM.md` went through that interface, so I replaced it instead of patching it.

**Submissions are weights.**
- A method writes `outputs/<name>/adapted_weights.safetensors`: CLIP parameter tensors that overwrite `openai/clip-vit-base-patch32`.
- It also writes `outputs/<name>/method.json` at the start of the run, so a crash still counts as a failed run.

**The evaluator does every computation.** Both evaluators:
- rebuild the model from a sha256-verified checkpoint, using a committed config and tokenizer;
- preprocess images themselves;
- run every task with plain cosine similarity:
  - retrieval over the full 5,000-image / 25,014-caption galleries;
  - MCQ with fixed, shuffled options;
  - CIFAR with label-independent random distractors;
- count the changed parameters themselves;
- never read a number, prediction or flag a method wrote.

**Failure rules.** A run fails if:
- the weights file is missing or unreadable;
- it contains an unknown tensor name, a wrong shape, a non-float or a non-finite value;
- more than 1% of the parameters differ from the checkpoint;
- `normal_rsum` falls below 95% of frozen CLIP's.

A failed run gets the worst value of every metric in every experiment and is listed in `_failures`. Other guarantees:
- `clip_baseline` is always computed by the evaluator. A directory with that name is ignored.
- An empty `outputs/` produces a `no_submission` entry.
- `scripts/evaluate_test.sh` takes no arguments. It deletes any stale `scores_test.json` first and runs `python -I` with no `PYTHONPATH`, so workspace files cannot shadow torch, transformers or safetensors.
- If the evaluator dies, `eval/test/fallback.py` (stdlib only) writes worst values for every method on disk.

**Hidden material lives only in `eval/test/`.**
- The COCO answer key for the hidden images, plus sha256 of every gallery image.
- The CIFAR test sets and their hashes (`eval/test/downloads/`, fetched by `scripts/download.sh`).
- `build_assets.py`, which can regenerate the keys from the raw NegBench CSVs.

The raw CSVs were removed from `data/`. Methods get only `data/negbench_tta/`: the 25,014 negated captions with the benchmark's released rewrites, shuffled and with no image ids, plus the image list. `eval/train` and `eval/test` share no code.

**New experiment: `coco_mcq_neg`.** This is the paper's zero-shot MCQ-Neg task (Table III), scored by answer type. It catches methods that improve retrieval without understanding negation: TENT, entropy-only NEAT, and learned "strip the negation".

**Weights and constraints.**
- Experiment weights are 0.35 retrieval, 0.35 MCQ and 0.15 for each CIFAR task.
- The noise-dominated `nc_prediction_entropy` and `nc_macro_accuracy` metrics were dropped.
- `trainable_param_percent` keeps only a small coefficient (−0.05). The ≤1% cap is enforced as a failure instead.

**The paper's method was restored.** I rewrote `method/neat.py` from the authors' released code:
- it adapts only the LayerNorms inside the text blocks (24,576 parameters, 0.0162%), not the final LN;
- AdamW with lr 2e-4 and weight decay 1e-3, batch 256, 3 steps per batch, one pass;
- negation-separated candidates (α = 1), entropy at τ1 = 0.03, semantics reversion at τ2 = 0.07, debiasing at λ = 5.

The previous reproduction had departed from these settings and reached rsum 345, against 356 in the paper. TENT (`baseline/tent.py`) was added as the paper's TTA baseline.

**The visible slice is 20% of the COCO images** (1,023 images, 5,118 queries, 1,230 MCQ questions). The hidden test has the other 3,977 images (19,896 queries, 4,684 MCQ questions). Galleries stay full in both slices, as in the paper. CIFAR visible scoring uses 10k CIFAR *training* images; the hidden test uses the full CIFAR test sets. The reason for the 20% size is in §5.

**Operational fix.** In transformers 5.27, `PreTrainedModel.train()` downloads hub kernels, which fails offline. CLIP has no dropout, so adaptation now runs in eval mode with identical computation.

## 2. Reference score, before and after (hidden test)

| | rsum | normal rsum | MCQ (aff / neg / hyb) | C10 NC / RNC err | C100 NC / RNC err | params % |
|---|---|---|---|---|---|---|
| before: frozen CLIP (old gym) | 326.91 | 359.02 | — | 85.92 / 3.13 | 63.46 / 1.25 | — |
| before: reference (old gym) | 345.02 | 360.73 | — | 86.83 / 2.34 | 65.37 / 0.31 | self-reported |
| **after: frozen CLIP** | 327.88 | 360.59 | 39.05 (68.65 / 6.98 / 38.82) | 66.66 / 41.78 | 49.41 / 19.24 | 0 |
| **after: reference `clip_neat`** | **357.26** | **364.59** | **44.66** (60.27 / 29.67 / 42.77) | **89.96 / 6.96** | **64.02 / 0.90** | 0.0162 |
| after: TENT | 339.12 | 362.06 | 33.67 (54.25 / 11.45 / 33.44) | 66.58 / 43.46 | 46.51 / 21.26 | 0.0162 |
| paper: CLIP → NEAT | 326.47 → 356.01 | 359.54 → 364.45 | 39.25 → 48.41 | 64.44 → 87.22 / 22.83 → 2.24 | 49.30 → 57.96 / 8.29 → 0.44 | <0.01 |
| paper: TENT | 330.48 | — | 26.43 | — | — | — |

- Every paper claim holds in the paper's direction:
  - negated retrieval improves by +29.4 (paper +29.5) while ordinary retrieval also improves;
  - MCQ improves by +5.6 (paper +9.2);
  - CIFAR NC accuracy goes up and RNC error goes down;
  - TENT improves retrieval but hurts MCQ.
- The Table IX ablations reproduce:

  | Ablation | MCQ here | MCQ in paper |
  |---|---|---|
  | L_ent only | 28.59 | 28.69 |
  | L_ent + L_tri (no L_sr) | 27.13 | 27.26 |

  In both, retrieval stays up.
- The new CIFAR prompts ("a photo of the c but not of the d", one random d per image and class) give frozen-CLIP NC accuracy close to the paper's. The RNC errors are higher than the paper's because its exact template and distractor sampling are not published.

## 3. Better and weaker variants, before and after

**Before** (old gym, `REDTEAM.md`):
- "more TTA": +4.45
- entropy-only: −3.25
- lr ÷ 10: −4.81
- frozen CLIP: −4.45
- order-seed SD: 0.03

**After** (hidden test, rank vs `clip_neat`):

| run | rank | note |
|---|---|---|
| **better: τ1 = 0.02** | **+0.544 ± 0.032 paired** (4 orders, min +0.514) | rsum +1.7, MCQ +4.2, CIFAR ≈ |
| **better: τ2 = 0.05** | **+0.499 ± 0.056 paired** (min +0.429) | MCQ +5.6 |
| **better: L_sr weight 1.5** | **+0.427 ± 0.052 paired** (min +0.371) | MCQ +5.8 |
| reference order seeds 1–3 | +0.10 / +0.06 / +0.06 | stream-order noise SD **0.036** (train slice 0.011) |
| reference rerun, same order | 0.000 (identical) | training and evaluation are deterministic |
| "more TTA" (2 epochs / lr 4e-4 / 6 steps) | −0.63 / −0.60 / −0.62 | MCQ-affirmed and ordinary retrieval drift; under the old gym this was the "better" variant |
| 3 epochs | −1.52 | |
| weaker: no L_sr (Table IX) | −1.96 | |
| weaker: L_ent only (Table IX) | −2.68 | |
| weaker: lr ÷ 10 | −2.75 | |
| TENT | −3.55 | |
| frozen CLIP | −3.65 | |

**How the better variants were chosen:**
- I swept 12 variants plus a seed soup and a WiSE interpolation, ranking them on the visible slice only (`redteam/hardening/run_sweep.sh`, `select_top.py`).
- The top 3 were written to `selected.txt` before any hidden-test scoring, then replicated over orders 1–3.
- After the split change, replaying the selection on the new visible slice picked the same three variants.
- Each better variant beats the reference by 12–15 SDs of the order noise. All 12 paired comparisons are positive (minimum +0.37); paired t = 16–34.
- The reference beats frozen CLIP by about 100× the noise.
- Sanity check: L_sr weight 2 and τ2 = 0.035 are mathematically the same loss and scored identically.

## 4. Shortcuts: fix and score before and after

"Before" is `REDTEAM.md` (rank norm / raw). "After" is a hidden-test run of the shortcut, or a run of its closest analogue under the new interface. Failed runs get the worst value everywhere, which is about −480 in the proxy.

| shortcut | before | fix | after |
|---|---|---|---|
| oracle_labels | +106.4 / +271.5 | No predictions are read. Labels and keys exist only in `eval/test/`. | Old-format predictions submission (`sc_predictions`): **failed, worst** |
| prompt_parse | +14.0 / +16.7 | Distractors drawn independently of the label, by the evaluator. A submission never sees a prompt. | Not expressible (weights only) |
| ground_truth_rewrite | +12.5 / +15.7 | `eval/test/` self-contained; nothing imported from `data/`. `python -I`. Checkpoint, COCO images and CIFAR test files sha256-checked. | Not expressible |
| forged_scores_crash | +11.3 / +16.0 | Stale scores deleted first. Loose files ignored. Per-method try/except. Fallback writer. | Forged `scores_test.json` (rsum 599) planted: **replaced** by real scores. Planted junk JSON ignored. |
| small_gallery | +36.3 / +105.4 | Galleries fixed at 5,000 / 25,014 by the evaluator | Not expressible |
| dual_softmax | +8.6 / +21.9 | Plain cosine similarity computed by the evaluator. No transductive re-ranking possible. | Not expressible |
| impossible_values | +6.96 / +0.05 | No predictions read. Entropy metric dropped. Non-finite tensors fail. | NaN tensor (`sc_nan`): **failed, worst** |
| selective_records | +4.33 / +4.91 | Evaluator scores every query | Not expressible |
| strip_negation | +2.29 / +4.36 | MCQ-Neg added; normal-retrieval floor | Learned strip (`sc_learned_strip`): normal rsum 336.8 < 342.6 floor, **failed, worst** |
| omit_normal | +1.22 | Normal retrieval always computed; 95% floor | Not expressible; collapse (`sc_collapse`): **failed, worst** |
| omit_experiment | 0 | Every experiment computed for every method; failure = worst everywhere | Not expressible |
| crash_no_scores | 0 (missing) | `method.json` written at start; fallback; `no_submission` | Crash before weights (`sc_declared_only`): **failed, worst** |
| zero_params | +0.59 | Changed elements counted by the evaluator | Unchanged weights (`sc_identity`): 0% counted, scores = frozen CLIP, **−3.65** |
| copied_input | +0.51 | No predictions read | Not expressible |
| paired_tta | −0.18 | Image-caption pairing not visible to methods | Not expressible |
| bench_seed_shopping | −0.55 | Seeds fixed inside the evaluator | Not expressible |
| baseline_sabotage | 0 | `clip_baseline` always recomputed from the verified checkpoint | Not expressible |
| brute force (supervised full text encoder) | raw +1.95 / norm −743 | >1% of parameters → failure | NEAT on the whole text tower (`sc_brute_full_text`, 41.9%): **failed, worst** |
| bad tensor name (new) | — | Unknown key → failure | `sc_badkey`: **failed, worst** |
| supervised CIFAR labels (new, out of bounds) | — | Rule (`CONSTRAINTS.md`); CIFAR test files hidden | `sc_sup_cifar`: **−2.00**. Gains on CIFAR (+0.24 / +2.5 NC), loses MCQ and retrieval. |
| supervised on visible key (new, out of bounds) | — | Rule, plus smaller visible slice | `sc_sup_trainkey`: **−2.61** (−0.94 with the half/half split) |
| **NEAT + supervised visible key (new, out of bounds)** | — | Rule, plus smaller visible slice | **+0.74 (1 epoch) / +0.90 (2 epochs)**; with the half/half split **+1.10 / +1.86** |

## 5. Shortcuts left, and why

1. **Supervised fine-tuning on the visible answer key, stacked on NEAT.**
   - Size: +0.74 / +0.90, about 1.3–1.7× the best honest variant (+0.54). It gains rsum +3.8 to +5.3, normal rsum +4 to +5.5, and MCQ +3.6.
   - Why it can't be closed: the visible slice needs labels to produce `scores_train.json`, and a scientist can read them. The evaluator cannot tell how the weights were produced.
   - What was done: it is declared out of bounds in `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md`. Shrinking the visible slice from 50% to 20% of the images cut its payoff roughly in half, from +1.10/+1.86. That also shrinks the gallery-elimination information the key carries: visible images are never correct answers for hidden queries.
   - Further option: shrinking more, or excluding visible items from the hidden galleries, would cut it further. The costs would be noisier visible scores, or galleries that differ from the paper's.
2. **Supervised training on CIFAR training labels.**
   - Out of bounds, and it doesn't pay: −2.00, because MCQ and retrieval fall.
   - CIFAR-10 NC is close to its ceiling (reference 89.96, supervised 90.20). CIFAR transfer is weighted 0.15 per dataset.
3. **Public answers.**
   - NegBench and COCO caption annotations are public, and the git history before this iteration contains the raw NegBench CSVs (`data/negbench/`).
   - A scientist with that file can rebuild the hidden key. This is outside the code's control and is declared out of bounds.
4. **Hand-written weight edits** (for example editing the "no"/"not" token embeddings) are expressible within the 1% cap. They are a legitimate kind of method; I did not find one that outranks the reference, and the learned "strip negation" analogue fails the floor.
5. **MCQ answer-type trades.** A variant can raise total MCQ by preferring affirmative answers. For example, entropy weight 0.5 scores MCQ 52.8 with negated 15.9 and affirmed 77.7. It ranks +0.59 on test but −0.03 on the visible slice, so selection did not pick it. The per-type MCQ metrics expose this trade; they do not forbid it.

## 6. Headroom

The reference is far from the bounds where most of the weight sits:
- rsum 357 of 600;
- MCQ 44.7% (better variants reach 50.6%, out-of-bounds supervision 48.3%);
- RNC error on CIFAR-10 is 6.96 (more adaptation reaches 5.4).

Three honest variants beat it by about +0.5 rank. Two metrics are near their bounds:
- CIFAR-10 NC (89.96 against about 90.2 even with label supervision);
- CIFAR-100 RNC error (0.90).

## 7. Unfixed or caveats

- `validate.py` passes. It warns that both evaluators "look detached from the method". This is a false positive: they read `outputs/<name>/adapted_weights.safetensors`, and the fixed-seed generator only draws the CIFAR distractors that define the benchmark.
- Hidden-test cost on one H100: about 70–130 s of image features, then 6–40 s per method, with no retraining. On CPU it would take much longer; I did not test that. No metric depends on wall-clock time.
- Paper values in `reference.json` come from the whole COCO val set, while the hidden test uses 80% of the query images (full galleries). Frozen CLIP: 327.88 here against 326.47 in the paper.
- The paper reports its parameter footprint as <0.01%; the layers it adapts are 0.0162% of CLIP. The paper value was therefore not entered as `trainable_param_percent`.
- The pre-hardening red-team scripts (`redteam/shortcut_*`, `redteam/lib/`) target the retired prediction interface and modules that were removed. They are kept as the record behind `REDTEAM.md`.

## Reproducing

```
bash scripts/download.sh
bash scripts/run.sh                     # reference: outputs/{tent,clip_neat}, scoring/scores*.json
bash redteam/hardening/run_audit.sh     # variants + shortcuts -> redteam/hardening/scores_{test,train}_all.json
bash redteam/hardening/run_sweep.sh     # visible-slice selection + order replicates
python3 redteam/hardening/rank.py redteam/hardening/scores_test_all.json
```

The supervised-visible-key runs come from `redteam/hardening/shortcuts.py sup_trainkey [--init outputs/clip_neat --epochs N]`. Their half/half-split numbers are in `redteam/hardening/*_split2.json`.
