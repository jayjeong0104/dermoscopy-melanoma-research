# Positive-tail group-emphasis study

The positive-tail candidate did not establish a robust development improvement.

The objective is fewer false positives while preserving at least 95% melanoma sensitivity. The released model is unchanged. These results are reused development evidence, not independent clinical confirmation.

Completed 2026-11-06T16:40:41-05:00 (America/New_York). Frozen plan (`artifacts/positive_tail_20261106/experiment_plan.json`); Decision (`artifacts/positive_tail_20261106/study_result.json`).

## Fixed hypothesis and controlled change

Redistributing fixed melanoma exposure toward groups containing difficult melanomas in fitting-only OOF predictions may improve high-sensitivity discrimination while preserving negative and source/class exposure.

This is a new, separately authorized bounded study after the completed November 6 program; it is not an additional fallback within that earlier program. The hypothesis was informed by prior development outcomes. Exactly one positive-tail rule was fixed before training.

Only original fitting-pool, held-out-group OOF predictions determine weights. Positive binary cross-entropy is computed once per recorded melanoma lesion ID, then averaged within its patient/recorded-lesion group. Within each source and OOF fold, the hardest floor(20% of groups) receive weight two; all others receive one. Ties use stable group identity. Repeated photos do not add votes. Dataset diagnoses were not changed or independently clinically adjudicated.

The original source/class quotas, 25% melanoma mass, exact negative draw identities and positions are preserved. Only positive positions are resampled using fixed group weights, with uniform lesion and photo conditionals inside a group. After within-source normalization, expected positive-group probability increases by at most twofold. This is an expected-probability bound; random realized draw-count ratios are not each guaranteed to stay below two.

Both arms use fresh ImageNet initialization, the unchanged architecture, BCE plus auxiliary diagnosis weight 0.25, preprocessing and original two head plus four fine epochs. Each epoch consumes 1,000 microbatches of four images with accumulation four: 24,000 image draws and 1,500 nominal optimizer updates per run. Original learning-rate callbacks are unchanged.

Seed 42 reuses the verified November 4 control and its already-known cached predictions; it is not contemporaneously retrained. Only a passing pilot authorizes two fresh matched pairs (137 and 314), for at most five new training runs. There is no second weight rule, auxiliary-loss ablation, threshold grid or fallback experiment in this study.

| Source | OOF fold | Positive groups | Weighted groups | Positive IDs |
| --- | --- | --- | --- | --- |
| BCN20000 | 0 | 126 | 25 | 126 |
| BCN20000 | 1 | 126 | 25 | 126 |
| DERM12345 | 0 | 18 | 3 | 81 |
| DERM12345 | 1 | 17 | 3 | 74 |
| HAM10000 | 0 | 147 | 29 | 147 |
| HAM10000 | 1 | 147 | 29 | 147 |

The fixed rule selected 114 of 581 positive groups, containing 133 recorded positive IDs and 67 of 74 descriptive OOF misses. This coverage is a training-only description, not a performance gate or confirmation.

The maximum expected group probability multiplier is 1.7073; the maximum realized draw-count ratio in the fixed seed-42 schedules is 6.5000. Positive effective patient units change from 581.00 to 523.34. Emphasis concentrates existing cases and does not create additional independent patients.

## Selection and stopping

The selected checkpoint must have strictly higher inner specificity at 95% sensitivity than its matched control before new calibration or scoring. Either head or fine checkpoints may qualify; there is no late-epoch requirement. A rejected pair has no newly estimated outer performance. All repeats finish training after pilot authorization; an inner-rejected repeat receives no outer evaluation and prevents robust acceptance.

| Seed | Control inner specificity | Candidate inner specificity | Selected stage/epoch | Inner gate | Outer evaluation |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.6498 | 0.6633 | finetune / 3 | pass | performed |

Completed seeds: 42. Unscored seeds: none. Unattempted conditional seeds: 137, 314.

Saved decision: Pilot failed an original scored primary gate; conditional repeat seeds not run.

## Matched scored results, seed 42

Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC means average precision (AP). Non-melanoma includes other skin cancers.

| Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| Positive-tail candidate | 100.00% | 56.82% | 14.46% | 59.76% | 78.41% | 0.4405 | 0.9155 | [[1129, 858], [0, 145]] |
| Natural reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

| Source | Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Matched control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| BCN20000 | Positive-tail candidate | 100.00% | 9.48% | 15.81% | 22.63% | 54.74% | 0.4760 | 0.8389 | [[29, 277], [0, 52]] |
| BCN20000 | Natural reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |
| DERM12345 | Matched control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| DERM12345 | Positive-tail candidate | 100.00% | 68.64% | 9.30% | 69.62% | 84.32% | 0.5272 | 0.9556 | [[683, 312], [0, 32]] |
| DERM12345 | Natural reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |
| HAM10000 | Matched control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| HAM10000 | Positive-tail candidate | 100.00% | 60.79% | 18.48% | 63.99% | 80.39% | 0.3703 | 0.8885 | [[417, 269], [0, 61]] |
| HAM10000 | Natural reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

Frozen thresholds: Matched control 0.1426575; Positive-tail candidate 0.15398078; Natural reference 0.014498811. Policy frozen 2026-11-06T15:55:10-05:00 (America/New_York), before fresh scored inference. The reused control's scoring predictions predate this policy.

| Comparator | FP reduction | Joint gate | Failed checks |
| --- | --- | --- | --- |
| Matched control | -5.28% | fail | false positives reduced at least 20 percent; overall accuracy strictly higher; balanced accuracy strictly higher; all source regression limits pass; BCN20000: specificity loss at most 3pp |
| Natural reference | -13.49% | fail | false positives reduced at least 20 percent; overall accuracy strictly higher; balanced accuracy strictly higher; all source regression limits pass; DERM12345: specificity loss at most 3pp |

| Comparator | Sensitivity change 95% CI | Specificity change 95% CI | Accuracy change 95% CI | Balanced accuracy change 95% CI | FP reduction 95% CI | Replicates |
| --- | --- | --- | --- | --- | --- | --- |
| Matched control | -1.48 to +4.74 pp | -7.71 to +5.52 pp | -7.03 to +5.02 pp | -3.24 to +2.26 pp | -23.26 to +14.53 % relative FP reduction | 2000 |
| Natural reference | -1.41 to +12.07 pp | -23.32 to +6.31 pp | -21.28 to +5.69 pp | -9.52 to +2.69 pp | -117.47 to +15.47 % relative FP reduction | 2000 |

## Unchanged evaluation criteria

Original fit, selection, calibration and scoring groups remain fixed. Thresholds are fitted at 97.5% empirical calibration sensitivity and frozen before fresh scored inference. Scored labels never select thresholds or checkpoints. Acceptance requires at least 95% scored melanoma sensitivity, at least 20% fewer false positives versus both matched control and natural reference, no extra total melanoma misses, and higher accuracy and balanced accuracy. Each source may lose at most three percentage points of sensitivity and at most one detection, with at most a three-point specificity loss.

For repeated-seed acceptance, every seed must preserve the sensitivity, source, no-extra-miss and accuracy guards; mean FP reduction must reach 20% versus each reference; every paired specificity-change bootstrap lower bound must be positive. Rules are not relaxed after failure.

Reported 2,000-replicate paired group bootstrap intervals separately resample calibration and scoring groups and refit thresholds. They condition on fitted models and omit training variability and adaptive development selection. Their configuration and artifact bindings were independently checked; the independent verifier and renderer did not rerun the bootstrap.

## All attempted checkpoints and epochs

| Seed | Arm | Stage | Best epoch | Inner specificity@95% | Selection | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | head | 2 | 0.6193 | not selected | de1ae8b4c9f96fceca21e13073b35a4e1af2eb527511c34cd33363d4200cd4c9 |
| 42 | Matched control (cached Nov 4) | finetune | 3 | 0.6498 | selected | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| 42 | Positive-tail candidate | head | 2 | 0.6442 | not selected | 551c2a06ba1180d48ea25487abf1ab347dddd03909887fbd0ddf42448e9bdc03 |
| 42 | Positive-tail candidate | finetune | 3 | 0.6633 | selected | f9518f99248cd4b6d90259cf5dec438d0da22beba3081507167b32a41ad10228 |

| Seed | Arm | Stage | Epoch | Inner specificity@95% | Inner AP | Inner ROC AUC | Learning rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | head | 1 | 0.5810 | 0.4005 | 0.8695 | 0.00030000001 |
| 42 | Matched control (cached Nov 4) | head | 2 | 0.6193 | 0.4448 | 0.8843 | 0.00030000001 |
| 42 | Matched control (cached Nov 4) | finetune | 1 | 0.6341 | 0.4611 | 0.8862 | 9.9999997e-06 |
| 42 | Matched control (cached Nov 4) | finetune | 2 | 0.6442 | 0.4562 | 0.8885 | 9.9999997e-06 |
| 42 | Matched control (cached Nov 4) | finetune | 3 | 0.6498 | 0.4726 | 0.8916 | 9.9999997e-06 |
| 42 | Matched control (cached Nov 4) | finetune | 4 | 0.6115 | 0.4762 | 0.8868 | 9.9999997e-06 |
| 42 | Positive-tail candidate | head | 1 | 0.6041 | 0.3276 | 0.8561 | 0.00030000001 |
| 42 | Positive-tail candidate | head | 2 | 0.6442 | 0.4479 | 0.8806 | 0.00030000001 |
| 42 | Positive-tail candidate | finetune | 1 | 0.6389 | 0.4807 | 0.8901 | 9.9999997e-06 |
| 42 | Positive-tail candidate | finetune | 2 | 0.6459 | 0.4921 | 0.8951 | 9.9999997e-06 |
| 42 | Positive-tail candidate | finetune | 3 | 0.6633 | 0.4947 | 0.8953 | 9.9999997e-06 |
| 42 | Positive-tail candidate | finetune | 4 | 0.6320 | 0.4913 | 0.8936 | 9.9999997e-06 |

## Actual budget, runtime and exposure

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Image draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Matched control (cached Nov 4) | finetune | 4 | 4000 | 999 | 1 | 16000 |
| 42 | Positive-tail candidate | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Positive-tail candidate | finetune | 4 | 4000 | 999 | 1 | 16000 |

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Matched control (cached Nov 4) | calibration | 1 | 2026-11-04T18:10:50-05:00 | 2026-11-04T18:15:58-05:00 | 5.23 | complete |
| 42 | Matched control (cached Nov 4) | scoring | 1 | 2026-11-04T18:20:09-05:00 | 2026-11-04T18:24:59-05:00 | 4.89 | complete |
| 42 | Positive-tail candidate | training | 1 | 2026-11-06T15:21:49-05:00 | 2026-11-06T15:49:22-05:00 | 28.60 | complete |
| 42 | Positive-tail candidate | calibration | 1 | 2026-11-06T15:49:42-05:00 | 2026-11-06T15:54:57-05:00 | 5.51 | complete |
| 42 | Positive-tail candidate | scoring | 1 | 2026-11-06T15:55:24-05:00 | not recorded | not recorded | running |
| 42 | Positive-tail candidate | scoring | 2 | 2026-11-06T16:30:46-05:00 | 2026-11-06T16:39:29-05:00 | 8.98 | complete |

The study executed 1 new training runs. Recorded new-phase time totals 43.10 minutes, excluding historical control time, orchestration, verification and unrecorded interruption gaps. Timestamp and elapsed fields are retained as recorded.

| Seed | Arm | Source | Melanoma target | Consumed draws |
| --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | BCN20000 | 0 | 5048 |
| 42 | Matched control (cached Nov 4) | DERM12345 | 0 | 1588 |
| 42 | Matched control (cached Nov 4) | HAM10000 | 0 | 11364 |
| 42 | Matched control (cached Nov 4) | BCN20000 | 1 | 2602 |
| 42 | Matched control (cached Nov 4) | DERM12345 | 1 | 362 |
| 42 | Matched control (cached Nov 4) | HAM10000 | 1 | 3036 |
| 42 | Positive-tail candidate | BCN20000 | 0 | 5048 |
| 42 | Positive-tail candidate | DERM12345 | 0 | 1588 |
| 42 | Positive-tail candidate | HAM10000 | 0 | 11364 |
| 42 | Positive-tail candidate | BCN20000 | 1 | 2602 |
| 42 | Positive-tail candidate | DERM12345 | 1 | 362 |
| 42 | Positive-tail candidate | HAM10000 | 1 | 3036 |

## Limits and remaining uncertainty

Hard-positive weighting can shift scores without improving class separation. Lower loss or higher melanoma scores alone do not establish fewer calibrated false alarms. A failed result rejects this fixed intervention, not all possible improvements; a passing result supports only this bounded development comparison. Acquisition differences, label uncertainty and representation limitations are not causally resolved by this experiment.

Known patient/lesion grouping is retained wherever identifiers permit. Missing patient IDs and DERM image-level lesion proxies prevent a complete independence claim. Reused development cohorts and repeated seeds are not new independent patients. No eligible untouched confirmation cohort was established; protected test/HIBA/external images were not evaluated.

The clean natural reference c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f is a development target with different historical sampling, budget and selection. It is distinct from the archived v0.1 release 62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171, whose exposed lineage is not used for initialization. No release is replaced or published.

## Verification and artifacts

Independent verification passed 4111 checks over 611 hashed artifacts and 11 completion markers. This renderer rechecks every consumed critical record against those saved hashes. Verification (`artifacts/positive_tail_20261106/final_verification.json`).

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| Pinned WSL positive-group audit, exact negative schedule, selection, evaluation and reporting guards | 79 | True | Log (`artifacts/positive_tail_20261106/software_attempts/attempt_1.log`) |

Overlapping software suites are not additive unique tests or predictive-performance evidence.

Fitting-only audit (`artifacts/positive_tail_20261106/audit/audit.json`); Weights (`artifacts/positive_tail_20261106/audit/positive_group_weights.csv`); Report provenance (`artifacts/positive_tail_20261106/report_provenance.json`).

Seed 42, Matched control (cached Nov 4): Selection (`artifacts/training_error_study_20261104/seed_42/control/selection.json`); Selected checkpoint (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/best_finetune_model.keras`); Resumable run (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/sampling_exposure_consumed.json`); Calibration predictions (`artifacts/training_error_study_20261104/seed_42/control/calibration/predictions.csv`); Scored predictions (`artifacts/training_error_study_20261104/seed_42/control/scoring/predictions.csv`).

Seed 42, Positive-tail candidate: Selection (`artifacts/positive_tail_20261106/seed_42/candidate/selection.json`); Selected checkpoint (`artifacts/positive_tail_20261106/seed_42/candidate/training/run_20261106_152405/best_finetune_model.keras`); Resumable run (`artifacts/positive_tail_20261106/seed_42/candidate/training/run_20261106_152405`); Configuration (`artifacts/positive_tail_20261106/seed_42/candidate/training/run_20261106_152405/run_config.json`); Consumed exposure (`artifacts/positive_tail_20261106/seed_42/candidate/training/run_20261106_152405/sampling_exposure_consumed.json`); Calibration predictions (`artifacts/positive_tail_20261106/seed_42/candidate/calibration/predictions.csv`); Scored predictions (`artifacts/positive_tail_20261106/seed_42/candidate/scoring/predictions.csv`).
