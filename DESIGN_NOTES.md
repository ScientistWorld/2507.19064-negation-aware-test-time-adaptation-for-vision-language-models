# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed train and test evaluators score JSON artifacts produced under `outputs/` and do not import from `method/`.
- Confirmed `evaluate_test.sh` calls `eval/test/evaluate.py` and defaults to `scoring/scores_test.json`, while `evaluate_train.sh` calls `eval/train/evaluate.py`.
- Confirmed there are no `scoring/scores_train.json` or `scoring/scores_test.json` stubs.
- Ran `bash -n` on both train/test shell scripts.
- Grepped for train/test cross-imports and forbidden paper-agreement metric names. Only documentation mentions the opposite slice; no executable cross-import was found.

## Changed

- Added CIFAR `nc_macro_accuracy` to both train and test evaluators. This makes class imbalance and easy-class overfitting visible instead of relying only on global top-1 accuracy.
- Added CIFAR `nc_prediction_coverage` to both train and test evaluators. This catches collapsed-label shortcut methods that can look better on a visible slice by predicting a narrow subset of classes.
- Added COCO retrieval `directional_recall_gap` and `normal_directional_recall_gap` to both train and test evaluators. These penalize methods that improve only one retrieval direction while leaving the bidirectional claim weak.
- Added a top-level `_slice` marker to train/test score files so accidental byte-identical train/test outputs are easier to spot.
- Updated `scoring/reference.json` with entries for the new metrics and added required `description` fields to all active metric definitions.

## Runtime Concerns For Runner Iteration

- The new CIFAR metrics depend only on existing `label` and `nc_pred` artifact fields, so they should work for current and future methods using the established artifact contract.
- The new retrieval gap metrics depend only on existing recall lists and target mappings already used for `rsum`.
- This iteration did not run evaluators or generate scores by design. The runner should check that `scoring/scores_train.json` and `scoring/scores_test.json` include the new metric keys for all three experiments.
- Existing `scoring/scores.json` predates these train/test additions and may not contain the new metrics until a normal evaluation run refreshes it.
