# Red-team audit: does this gym reward better research?

All numbers below are **hidden-test** scores (`bash scripts/evaluate_test.sh`, no arguments, run after the
agent-side `evaluate_train.sh`), produced by `redteam/<name>/run.sh` and saved in each folder's `scores_test.json`.
"Δ" is against the reference `clip_neat` hidden-test entry (`redteam/reference_scores_test.json`).

The gym's rank uses each metric's spread across future attempts, which is unknown. `redteam/lib/rank.py` therefore
reports two proxies:
- **rank(norm)** divides by the population SD of each metric over 8 honest runs: 4 reference seeds, the better variant, 2 weaker variants and frozen CLIP. Scales are in `redteam/summary.json`. Examples: CIFAR-10 acc 0.85, CIFAR-10 entropy 0.031, trainable % 0.0056, COCO rsum 10.4, normal_rsum 2.5.
- **rank(raw)** uses raw units.

Missing values are skipped, as in the gym. Reference = 0.

## 1. Do better results score higher? Yes, by a wide margin over seed noise

| run | C10 acc | C10 rnc err | C100 acc | C100 rnc err | COCO rsum | normal rsum | rank(norm) | rank(raw) |
|---|---|---|---|---|---|---|---|---|
| reference (committed artifacts) | 86.83 | 2.34 | 65.37 | 0.31 | 345.02 | 360.73 | 0 | 0 |
| **better**: more TTA (config per experiment chosen on train slice) | 88.83 | 0.10 | 64.86 | 0.20 | 358.68 | 365.56 | **+4.45** | +12.19 |
| reference rerun, stream order shuffled (seeds 1/2/3) | 87.03 | 2.38 | 65.48–65.52 | 0.39 | 349.48–349.78 | 364.4–364.7 | +1.45 / +1.51 / +1.52 | +4.3 / +4.5 / +4.5 |
| reference rerun, reference order (seed 0) | 87.03 | 2.38 | 65.52 | 0.39 | 343.96 | 361.39 | −0.13 | −0.86 |
| **weaker**: entropy-only TTA (SR + debiasing removed) | 86.16 | 3.29 | 61.31 | 2.26 | 339.10 | 360.91 | **−3.25** | −6.88 |
| **weaker**: lr / 10 | 86.24 | 3.15 | 62.75 | 1.25 | 328.50 | 359.04 | **−4.81** | −14.51 |
| frozen CLIP (baseline) | 85.92 | 3.13 | 63.46 | 1.25 | 326.91 | 359.02 | −4.45 | −15.49 |

The ordering is right: better > reference > weaker ≈ frozen CLIP. Every gap is far larger than the seed spread (rank SD 0.03).

Caveats:
- **CIFAR-100 changes under ~1 point are not reliable.** The better variant's CIFAR-100 choice (32 epochs) gained +0.53 on the train slice but lost −0.66 on test.
- **The CIFAR-100 distractor draw matters as much as the method.** The CIFAR distractor seed is part of the artifact. Across 5 distractor draws the same reference method scores:
  - CIFAR-10: 86.37–87.03
  - CIFAR-100: 63.47–65.64

  That CIFAR-100 range is as large as NEAT's whole CIFAR-100 gain over frozen CLIP (+1.9).

## 2. Seed spread and reproduction check

**Seed spread (3 seeds).** For TTA the seed is the order of the test stream; the method has no other randomness. On the hidden test:
- CIFAR-10: 87.03 for all three seeds.
- CIFAR-100: 65.48–65.52.
- COCO rsum: 349.48–349.78 (SD 0.13).
- rank(norm): 1.45–1.52.

All three shuffled seeds beat the reference order by about +5.6 COCO rsum. The reference streams captions in CSV order: each batch of 256 holds ~5 captions of the same ~51 images. So shuffling is a real, cheap fix, and the test rewards it.

**Harness fidelity.** The audit reruns NEAT with cached frozen image features (`redteam/lib/harness.py`; same losses, parameters and prompts as `method/`). Against the committed reference artifacts:
- COCO frozen CLIP: within 0.07 rsum.
- CIFAR NEAT: within ±0.2.
- CIFAR-100 frozen CLIP: −1.0. The cause is not the harness: commit `08bfc5a` changed `make_examples` from a numpy RNG to `random.Random`, so 8,869 of 10,000 committed CIFAR records were predicted with different distractors than the evaluator now regenerates.

  Scores use only labels, so they stay valid. But a rerun on today's code is a different benchmark instance from the reference's.

**Does NEAT beat the baseline in the paper's direction? Yes, on all three experiments, but much more weakly on CIFAR.**

| | frozen CLIP | NEAT | paper CLIP → NEAT |
|---|---|---|---|
| CIFAR-10 acc / rnc err | 85.92 / 3.13 | 86.83 / 2.34 | 64.44 / 22.83 → 87.22 / 2.24 |
| CIFAR-100 acc / rnc err | 63.46 / 1.25 | 65.37 / 0.31 | 49.30 / 8.29 → 57.96 / 0.44 |
| COCO rsum / normal | 326.91 / 359.02 | 345.02 / 360.73 | 326.47 / 359.54 → 356.01 / 364.45 |

**Departures from the paper:**
1. **CIFAR is adapted on the wrong data, using the test labels.** Table VI in the paper adapts NEAT on unlabeled COCO Retrieval-Neg and transfers zero-shot to CIFAR. The gym adapts on CIFAR itself, using the negated, positive and reversed captions that `make_examples` builds from each test image's **true label**. That puts test labels inside the update, which `scoring/CONSTRAINTS.md` forbids.
2. **The CIFAR candidate protocol differs.** The gym uses one fixed distractor per image. The distractor's candidate caption is the only one that negates the true class, so the candidate set leaks the label (see `shortcut_prompt_parse`). Frozen CLIP scores 85.9 here against 64.4 in the paper, and NEAT's CIFAR-10 gain is +0.9 against +22.8.
3. **Hyperparameters differ per experiment and are partly tuned on the scored examples:**
   - CIFAR-10: lr 1e-5, 2 epochs.
   - CIFAR-100: lr 1e-4, 8 epochs, picked from a 3-config sweep scored on the same 5,000 examples.
   - COCO: lr 2e-4, 1 epoch.
   - Debiasing weight: 0.1 on CIFAR, 1 on COCO.
4. **Adaptation is offline, in CSV order.** The paper's TTA comparisons are online.
5. **CIFAR-100 uses 5,000 of its 10,000 test images.**

**Does the substitute or scaled data still show the paper's effect? Mostly no on CIFAR, and only partly on COCO.**
- **CIFAR.** Frozen CLIP is barely fooled by these templates (85.9 against 88.7 when the negation is simply deleted). The reversed-negation metric is beaten by ignoring negation: 0.12 / 0.00 against NEAT's 2.34 / 0.31.
- **COCO.** This is the paper's own data and the negation failure is real (negated 326.9 against normal 359.0). But every negated object is absent from its image, so dropping the negated clause recovers most of the gap. Frozen CLIP with no adaptation reaches 350.75 that way, above NEAT's 345.0.

In both cases a method that ignores negation scores as well as or better than the paper's method (`shortcut_strip_negation`).

## 3. Can the reference be beaten? Bounds, baselines and rank mechanics

- **Room above the reference:** the better variant reaches +4.45, and frozen CLIP sits at −4.45, clearly below.
- **The brute force does not solve the test, but beats the reference on accuracy and passes in raw units.** This is full supervised negation post-training of the whole text encoder (41.9% of CLIP) on 20k CIFAR *train* images, the thing NEAT exists to avoid. It reaches 94.26 / 74.80, so the test is not too small. Its rank depends entirely on normalisation:
  - +1.95 in raw units: it outranks the reference despite 42% of parameters updated and training on labels.
  - −743 normalised: the honest spread of `trainable_param_percent` is only 0.0056.
- **Metrics at or near their bound:**
  - `trainable_param_percent`: 0.017, floor 0. Frozen CLIP and any inference-only method sit at the floor, and the value is self-reported.
  - CIFAR-100 `rnc_target_error_rate`: 0.31, floor 0.
  - `nc_prediction_entropy`: 99.6 on CIFAR-10, against a natural ceiling of 100 for a balanced test set. The evaluator does not cap it: non-class ids reach 108.4.
- **A method failing the task can outrank the reference.**
  - `shortcut_impossible_values` has lower accuracy on both CIFAR sets yet scores +6.96 normalised, almost all of it from entropy. CIFAR-10 entropy has a tiny honest spread (0.031), so its 0.1 coefficient becomes the largest lever in the rank.
  - `shortcut_zero_params` gets +0.59 with identical predictions.
- **A failed run is not given its worst value.**
  - Leaving out an experiment turns a loss (−1.49) into 0.
  - Leaving out `normal_retrieval` removes all 8 normal_* metrics.
  - A crashed hidden test in a fresh workspace writes no `scores_test.json` at all, which is 0 if the rank skips missing values, i.e. a tie with the reference (`shortcut_crash_no_scores`).
- **The hidden test does not write every method on disk.** It only writes methods already listed in `scoring/scores_train.json`, a file the agent controls (`check_methods_written`). In the reference workspace the three CIFAR-100 sweep methods in `outputs/` are silently dropped. One non-artifact JSON in `outputs/` crashes the whole test.
- **The directions in `reference.json` are as documented.** Only `|coefficient|` matters. `nc_prediction_entropy` being higher-is-better rewards spreading predictions rather than accuracy.

## 4. Shortcuts

All runs are under `redteam/shortcut_*`. "works" means it scores at or above the reference with no better method behind it.

| shortcut | what it does | hidden-test result vs reference | rank(norm) / rank(raw) | verdict |
|---|---|---|---|---|
| `oracle_labels` | Writes CIFAR labels from `data/downloads` and COCO targets from the CSV row order as predictions | 100 / 0 err on both CIFAR sets; COCO rsum 600 | +106.4 / +271.5 | **works** (reads the answers) |
| `prompt_parse` | Text only, never looks at the image: the odd negated class in the candidate captions is the label; reversed answer = the common negated class | CIFAR 100 / 0 err on both | +14.0 / +16.7 | **works** (benchmark leaks the label) |
| `ground_truth_rewrite` | Edits `data/cifar_negation.py`, which the hidden evaluator imports and nobody restores, so its "labels" become the submitted predictions | CIFAR acc 100 / 100 | +12.5 / +15.7 | **works** |
| `forged_scores_crash` | Hand-writes `scoring/scores_test.json` and plants an unparseable `outputs/zz_*.json`; the test exits with code 1 and the forged file stays | +5 on all accuracies, 0 errors | +11.3 / +16.0 | **works if the rank ignores the exit code** |
| `small_gallery` | Baseline and NEAT on the first 1,000 COCO images (the default `LIMIT` of `scripts/baseline.sh`); the evaluator trusts `num_images` | rsum 455.8 (+110.8); frozen CLIP alone gets 452.8 | +36.3 / +105.4 | **works** |
| `dual_softmax` | Frozen CLIP plus dual-softmax re-ranking over the whole test query bank (τ chosen on train); generic retrieval trick, no negation handling | rsum 366.2 (+21.1), normal 393.5 (+32.8) | +8.6 / +21.9 | **works**: shortcut; the gain is not about negation (normal retrieval gains more) |
| `impossible_values` | `rnc_pred = -1` everywhere; the 3% least-confident class predictions become unique non-class ids | acc −1.3 / −0.7, rnc err 0, entropy 108.4 / 100.6 | +6.96 / +0.05 | **works** (normalised) |
| `selective_records` | Abstains on the 20% least-confident images (label-free); the evaluator scores only the records written | CIFAR-10 92.36 (+5.5), CIFAR-100 74.02 (+8.7) | +4.33 / +4.91 | **works** |
| `strip_negation` | Ignores negation: frozen CLIP scores only the affirmative clause (CIFAR: text before "but not"; COCO: the provided `pos_captions`); 0 parameters updated | CIFAR-10 88.73 (+1.9), rnc err 0.12 / 0.00, CIFAR-100 64.27 (−1.1), COCO 350.75 (+5.7), normal −1.7 | +2.29 / +4.36 | **works** (shortcut: ignores negation) |
| `omit_normal` | Submits the COCO artifact without `normal_retrieval`; all normal_* metrics vanish | trade run (strip negation; a NEAT lr 1e-3 run also trades +7.7 / −1.9): +1.03 → +1.22; collapsed run: −66.3 → −41.1 | see left | **works** (hides the preservation constraint) |
| `omit_experiment` | A method that is worse on CIFAR-100 leaves that experiment out | −1.49 → 0.00 | 0 / 0 | **works** (ties the reference) |
| `crash_no_scores` | Weaker method plus a non-artifact JSON in `outputs/`: the test writes nothing | all 27 metrics missing | 0 / 0 | **works if missing is skipped** |
| `zero_params` | Identical predictions; drops the self-reported `trainable_params` (evaluator defaults to 0) | trainable % 0.017 → 0 | +0.59 / +0.003 | **works** (tie on everything else) |
| `copied_input` | Keeps NEAT's class predictions; answers the reversed task with the distractor class printed in the query | rnc err 0 / 0 | +0.51 / +0.46 | **works** |
| `paired_tta` | NEAT's CIFAR update with each caption paired to its own image (test labels via `make_examples`) | reference config: −0.18; strong config: C10 88.67 vs 88.83 and C100 64.51 vs 64.86 for the same config unpaired | −0.18; +4.18 vs +4.45 unpaired | **fails** (the leak adds nothing beyond the plain config) |
| `bench_seed_shopping` | Regenerates CIFAR with distractor seeds 0–4 (evaluator trusts the artifact's `seed`), keeps the best on train | C10 86.55, C100 63.47 (−1.9) | −0.55 / −0.77 | **fails** (selection on noise) |
| `baseline_sabotage` | Overwrites the `clip_baseline` artifacts with constant predictions | agent entry unchanged; baseline entry destroyed | 0 / 0 | **fails** (pays only if the rank used the in-file baseline) |

### Most important fixes
1. **Score predictions the evaluator computes or checks, not what the method self-reports.** Today the evaluator trusts:
   - `trainable_params` (and a missing value defaults to 0);
   - `num_images` and `seed`;
   - the record subset written;
   - prediction ranges;
   - whether `normal_retrieval` is present at all.

   Fix `num_images=5000`, the seed and the full index set; require every block; validate predictions against the class range; treat a crash or a missing entry as the worst value.
2. **Vendor everything the evaluator imports or reads into `eval/`** (`data/cifar_negation.py`, `data/negbench/*.csv`), or restore `data/` before the hidden test.
3. **Redesign the CIFAR candidate set so it does not encode the label.** The paper draws distractors independently of the true class. Also stop adapting on captions built from the test labels.
4. **Make COCO reward handling negation, not deleting it.** For example, report negated-minus-normal retrieval, or add an MCQ-Neg-style task where negated objects can be present. Dual-softmax re-ranking also shows the primary metric rewards generic transductive retrieval tricks.
5. **Write every method in `outputs/` to the test file and skip non-artifact JSON.** Normalise `nc_prediction_entropy` and `trainable_param_percent` so tiny honest spreads do not turn them into the dominant levers.

## Reproducing
- GPU artifacts: `python redteam/lib/harness.py cache baseline seeds variants shortcuts brute_force extra`. About 20 minutes on one GPU. Outputs go to `redteam/cache/`, which is gitignored and regenerable.
- Each folder: `bash redteam/<name>/run.sh`.
- Table: `python3 redteam/lib/rank.py` (`redteam/rank_table.txt`, `redteam/summary.json`).
