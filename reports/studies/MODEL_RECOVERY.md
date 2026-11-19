# Model recovery, 2026-09-06

## Decision

Retain `artifacts/melanoma_v1/run_20260822_111527/best_model.keras` as the research reference. No model or source image was deleted or overwritten. The completed SIIM candidate did not pass the validation-only comparison. Three simple probability ensembles (25%, 50%, 75% SIIM-model weight) also failed the development gate.

This does not establish that SIIM data is harmful. The earlier experiment changed data, loss, sampling, trainable layers, learning rates, and total training steps simultaneously. Its regression cannot identify which change caused the problem.

## Verified results

Both models use the same 4,177 validation lesions. At 95.17% sensitivity:

| Validation metric | Older reference | SIIM candidate |
| --- | ---: | ---: |
| Average precision (reported as PR AUC) | 0.5657 | 0.5159 |
| ROC AUC | 0.9322 | 0.9104 |
| Specificity | 72.68% | 62.67% |
| False positives | 1,062 | 1,451 |
| False negatives | 14 | 14 |

The previously broken DERM12345 evaluation and the skipped PH2 evaluation are now complete. External results are descriptive only; they did not select the reference checkpoint or tune thresholds.

| External dataset | Older ROC AUC / AP | SIIM ROC AUC / AP | Accuracy at 0.5, older / SIIM |
| --- | --- | --- | --- |
| DERM12345, 2,484 unique images | 0.9679 / 0.6972 | 0.9499 / 0.6633 | 95.77% / 91.59% |
| PH2, 200 images | 0.8448 / 0.6738 | 0.7431 / 0.4826 | 85.00% / 74.00% |

Accuracy at 0.5 is not the high-sensitivity operating point. At their separately validation-selected operating thresholds, DERM specificity is 81.43% versus 59.45%, with sensitivity 97.56% versus 98.78%. For PH2, specificity is 45.00% versus 30.63%, with sensitivity 90.00% versus 92.50%. The extra sensitivity comes with many more false alarms. DERM is 96.70% negative, so even a useless always-negative classifier exceeds 95% raw accuracy there.

The DERM comparison was checked for identical image IDs, patient IDs, SHA-256 hashes, and labels. No exact training-image overlap was found. One byte-identical external duplicate was excluded from scoring; both physical source files remain. PH2 and DERM have been examined repeatedly during development, so neither provides a newly independent final confirmation.

## Controlled pilot

The experiment `artifacts/recovery_pilot_20260906` completed successfully at **2026-09-06 01:26:27 EDT**, about 67 minutes after its first training process started. The conversation usage limit did not stop the detached training. Both arms completed one head epoch and two fine-tuning epochs, followed by validation. No training remains active as of the September 6 morning check.

Inspect `status.json`, `driver.log`, `control.log`, `added_siim.log`, and `validation.log` for the recorded result. `bash launch_recovery_pilot.sh` now recognizes completion and does not repeat training or evaluation. A kernel lock and process check reject overlapping active work.

Both arms start from the intact older checkpoint. The control uses 19,328 training images; the added-SIIM arm uses 52,021. They use the same loss, sampling policy, seed, learning rates, and 3,000-batch budget each: one head epoch plus two fine-tuning epochs, 1,000 batches per epoch, batch size 4, accumulation 2. These epochs are fixed-budget sampling intervals, not full passes through each dataset. Validation/test memberships are unchanged and checked for exact-hash, lesion, and split-group overlap with training.

The pilot does not run test inference or automatically promote a model. It evaluates the baseline and pilot checkpoints on validation using an identical single-view policy and records a recommendation in `validation_report.json`. A useful signal must be confirmed with a larger controlled budget and additional patient-grouped validation folds before any final external confirmation. A short single-seed negative result is not proof that extra data cannot help.

### Pilot outcome

| Single-view validation metric | Baseline | Control fine-tune | Added-SIIM fine-tune |
| --- | ---: | ---: | ---: |
| Average precision | 0.5641 | 0.5668 | 0.5566 |
| ROC AUC | 0.9319 | 0.9328 | 0.9312 |
| Specificity at 95.17% sensitivity | 72.45% | 71.73% | 71.62% |
| False positives | 1,071 | 1,099 | 1,103 |

No pilot checkpoint passed the predeclared development gate. The small control average-precision gain is not a demonstrated generalization improvement: its paired split-group bootstrap interval includes zero, while specificity is worse. These intervals are conditional on validation-selected blends/thresholds and do not account for selection or seed variation. The baseline remains unchanged; full retraining was not automatically expanded.

### Error audit and next experiment

`error_analysis.json` records per-source/per-diagnosis errors and 1,000 paired bootstrap resamples over 2,411 split groups. `validation_error_review.csv` identifies difficult validation lesions, prioritizing persistent false negatives; these are review cases, not proposed label corrections or training additions.

In the baseline single-view validation analysis, nevi account for 731 false positives and benign keratoses for 168: together 899 of 1,071 false alarms (83.94%). BCN specificity is only 46.64% at the shared threshold, versus 70.02% for HAM and 82.47% for DERM. This descriptive source difference does not prove a device or acquisition effect. Eleven missed melanomas persist across both pilot fine-tunes.

The next justified training hypothesis is to distinguish difficult non-melanoma lookalikes better, using **training-only** hard-negative selection with source balancing and protected melanoma sensitivity. The implementation and bounded two-seed protocol are documented in `TARGETED_RECOVERY.md`; inspect its run's `status.json` for current execution state. Validation examples must not be transferred into training or deleted to improve scores. Review difficult labels only with independent expert adjudication. The negative SIIM pilot result is not an accuracy improvement.

## Engineering changes

The external overlap reader now preserves string identifiers and avoids the reproduced pandas mixed-type CSV parsing crash. Tests cover leading-zero patient overlap, exact duplicates, weighted TTA inputs, fixed training budgets, unchanged holdouts, resume behavior, and rejection of worse models. The fresh-process finalizer writes a validation-only `promotion_decision.json`; this is a research screening gate, not deployment approval.

The current binary target is melanoma versus not melanoma. It is not a general skin-cancer detector, and no clinical readiness or 95%-accuracy guarantee is claimed. The pilot deliberately avoids changing legacy eight-view inference or historical calibrations while comparing checkpoints.
