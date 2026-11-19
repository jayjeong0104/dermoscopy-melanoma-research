# BCN false-positive audit and controlled auxiliary-loss experiment

Reporting note: the frozen renderer initially failed because it expected the gradient key `limits`, while the completed diagnostic saved `limitations`. A separate post-run adapter aliases that key only in memory. Frozen sources, raw evidence, metrics, evaluation rules and the rejection decision are unchanged. Retained failed reporting attempt (`artifacts/bcn_aux_weight_20261106/report_attempts/attempt_1_frozen_renderer_failure.json`).

The fixed increased-auxiliary candidate was rejected under the predefined rules.

These are reused development data. No independent clinical confirmation, automatic promotion or released-model replacement is established.

Completed 2026-11-06T19:36:56-05:00. Frozen plan (`artifacts/bcn_aux_weight_20261106/experiment_plan.json`); Decision (`artifacts/bcn_aux_weight_20261106/study_result.json`).

## Fitting-only cause investigation

Original fitting-only held-out-group OOF models supplied the error audit. Counts below describe historical diagnostic models, not new candidate performance. Non-melanoma includes other cancers. No labels were clinically readjudicated.

| Diagnosis | All BCN OOF false positives | Outside heavy-border category |
| --- | --- | --- |
| NV | 496 | 427 |
| BCC | 294 | 222 |
| BKL | 138 | 95 |
| AK | 79 | 43 |
| SCC | 53 | 36 |
| DF | 14 | 8 |
| VASC | 12 | 9 |

| Historical BCN FP subset | Recorded lesions | Multiple views | Every view positive | Majority positive | Mixed calls across views |
| --- | --- | --- | --- | --- | --- |
| All false positives | 1086 | 929 | 880 | 1063 | 206 |
| Outside heavy-border category | 840 | 730 | 668 | 819 | 172 |

Repeated high scores across lesion views weaken a single-photo outlier explanation. They do not distinguish morphology, magnification, device or label ambiguity. Probability agreement between heads does not establish gradient compatibility.

## Local gradient diagnostic and fixed candidate

At unchanged fitting-only OOF checkpoints, the diagnostic compared binary BCE gradients gB with weighted auxiliary CE gradients gA=.25*dCE at shared features and projection parameters. q=dot(gB,gA)/||gB||²; negative q indicates local opposition. No optimizer steps were taken.

Original diagnostic rule for considering auxiliary removal (failed): Auxiliary ablation is supported only if both folds show negative mean q on BCN negative-FP shared-feature gradients and negative cosine for a majority of those FP samples; report parameter-gradient agreement and magnitude, not only sign. No threshold search or parameter fit.

The zero-weight proposal was rejected before training. The increased-weight hypothesis was selected after inspecting these fitting-only results; it was not preregistered by the original gradient diagnostic. The fixed weight 0.5 is a pragmatic pilot choice, not an estimated optimum or promised improvement. No outer labels selected it.

| Fold | Stratum | Gradient location | Valid samples | Mean cosine | Mean q | Opposing fraction | Combined reversal fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | FP | feature | 54 | 0.0959 | 0.0324 | 33.33% | 0.00% |
| 0 | FP | projection_parameters | 54 | 0.1686 | 0.0639 | 25.93% | 0.00% |
| 0 | TN | feature | 47 | -0.0025 | -0.3560 | 61.70% | 6.38% |
| 0 | TN | projection_parameters | 47 | -0.0240 | -0.4918 | 65.96% | 12.77% |
| 0 | MEL | feature | 32 | 0.3990 | 0.1322 | 0.00% | 0.00% |
| 0 | MEL | projection_parameters | 32 | 0.5670 | 0.1954 | 0.00% | 0.00% |
| 1 | FP | feature | 52 | 0.1159 | 0.0471 | 19.23% | 0.00% |
| 1 | FP | projection_parameters | 52 | 0.1762 | 0.0642 | 21.15% | 0.00% |
| 1 | TN | feature | 41 | 0.0738 | 0.0390 | 29.27% | 0.00% |
| 1 | TN | projection_parameters | 41 | 0.0938 | 0.0325 | 34.15% | 0.00% |
| 1 | MEL | feature | 32 | 0.3063 | 0.0979 | 0.00% | 0.00% |
| 1 | MEL | projection_parameters | 32 | 0.4459 | 0.1434 | 0.00% | 0.00% |

Diagnostic limitations: Inference-mode local proxy omits dropout, augmentation, AdamW state, backbone-wide gradients, gradient clipping and real training batches. FP/TN-stratified diagnosis-capped sample is enriched and cannot estimate population interference prevalence. One image per recorded lesion may not itself meet the lesion-level FP rule. Missing patient IDs preclude complete patient independence. This diagnostic alone cannot prove training-time causality.

The auxiliary directions aligned on average with sampled false-positive and melanoma gradients in both folds. Counterevidence matters: true-negative gradients opposed the binary objective in fold 0, while fold 1 differed. Increasing auxiliary strength may create new false positives. The table retains these true-negative groups; enriched samples are not population estimates.

Only auxiliary diagnosis loss weight changes from 0.25 to 0.5. Both arms use the unchanged original trainer, full model topology, sampling, preprocessing, augmentation, BCE, optimizer, fresh ImageNet initialization, 2 head plus 4 fine-tuning epochs and all 24,000 image draws. The auxiliary output is trained in both arms; this study evaluates the direct melanoma head and establishes no clinical diagnosis claim. Seed 42 reuses the fixed verified historical control.

## Evaluation and stopping rules

Checkpoint selection maximizes inner specificity at95% sensitivity with earliest-stage/epoch ties. Strict improvement over matched control is required before fresh calibration/scoring. Separate calibration groups set a global97.5%-recall threshold, frozen before scoring. Protected test/HIBA/external cohorts remain unused.

Acceptance requires ≥20% fewer false positives versus both control and natural reference, ≥95% scored melanoma sensitivity, no extra total melanoma misses, higher accuracy and balanced accuracy; each-source sensitivity/specificity loss≤3pp and extra misses≤1. BCN specificity must strictly increase. Only a full pilot pass authorizes exactly seeds137/314; every repeat must retain the safety/accuracy/source/BCN guards, mean FP reduction≥20%, and each paired specificity95%CI lower bound>0.

Completed seeds: 42. Unattempted seeds: 137, 314.

Saved decision: Pilot failed inner selection; no new outer inference or repeat training..

## Seed 42: descriptive aggregate inner selection

Support: 173 melanoma and 2296 non-melanoma recorded lesion IDs. These same labels selected the checkpoint and inner operating threshold. Results are selection-biased, aggregate across sources, and not a separately calibrated sensitivity claim.

| Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC-AUC | Confusion matrix [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 95.38% | 64.98% | 17.03% | 67.11% | 80.18% | 0.4726 | 0.8916 | [[1492, 804], [8, 165]] |
| Double auxiliary weight | 95.38% | 64.68% | 16.91% | 66.83% | 80.03% | 0.4655 | 0.8908 | [[1485, 811], [8, 165]] |

The inner gate failed. No new calibration threshold, outer scored metrics, source-specific candidate operating results, or outer bootstrap was produced for this pair.

## Uncertainty and remaining bottleneck

No outer bootstrap was run. The single-seed inner results provide no independent or repeated-seed confidence interval. The failed gate prevented further evaluation.

This tests one fixed auxiliary-loss increase. Local inference-mode gradient opposition is not proof of training-time causation, and a failed candidate does not identify whether morphology, acquisition variation or label uncertainty is the remaining primary limitation. Missing patient IDs and DERM image proxies limit independence. No eligible untouched confirmation cohort was established.

## Attempted checkpoints, budgets and runtime

| Seed | Arm | Stage | Best epoch | Inner specificity@95% | Selection | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov4) | head | 2 | 0.6193 | not selected | de1ae8b4c9f96fceca21e13073b35a4e1af2eb527511c34cd33363d4200cd4c9 |
| 42 | Matched control (cached Nov4) | finetune | 3 | 0.6498 | selected | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| 42 | Double auxiliary weight | head | 2 | 0.6337 | not selected | 3b7cfecb1740d9eb4c4871b5aeec88efc0c97dcef714f5ce3f7fe5421b0b570a |
| 42 | Double auxiliary weight | finetune | 3 | 0.6468 | selected | 003539aeee3949c22fa0c650350d84afd8b396035d63eb35fb1480f5c5cd2514 |

| Seed | Arm | Stage | Epoch | Inner specificity@95% | AP | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov4) | head | 1 | 0.5810 | 0.4005 | 0.8695 |
| 42 | Matched control (cached Nov4) | head | 2 | 0.6193 | 0.4448 | 0.8843 |
| 42 | Matched control (cached Nov4) | finetune | 1 | 0.6341 | 0.4611 | 0.8862 |
| 42 | Matched control (cached Nov4) | finetune | 2 | 0.6442 | 0.4562 | 0.8885 |
| 42 | Matched control (cached Nov4) | finetune | 3 | 0.6498 | 0.4726 | 0.8916 |
| 42 | Matched control (cached Nov4) | finetune | 4 | 0.6115 | 0.4762 | 0.8868 |
| 42 | Double auxiliary weight | head | 1 | 0.5684 | 0.3726 | 0.8644 |
| 42 | Double auxiliary weight | head | 2 | 0.6337 | 0.4378 | 0.8833 |
| 42 | Double auxiliary weight | finetune | 1 | 0.6420 | 0.4516 | 0.8855 |
| 42 | Double auxiliary weight | finetune | 2 | 0.6416 | 0.4486 | 0.8883 |
| 42 | Double auxiliary weight | finetune | 3 | 0.6468 | 0.4655 | 0.8908 |
| 42 | Double auxiliary weight | finetune | 4 | 0.6163 | 0.4692 | 0.8871 |

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Image draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov4) | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Matched control (cached Nov4) | finetune | 4 | 4000 | 999 | 1 | 16000 |
| 42 | Double auxiliary weight | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Double auxiliary weight | finetune | 4 | 4000 | 999 | 1 | 16000 |

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov4) | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Double auxiliary weight | training | 1 | 2026-11-06T19:09:21-05:00 | 2026-11-06T19:36:51-05:00 | 28.44 | complete |

New training runs: 1. Recorded new-phase time: 28.44 minutes, excluding audit, verification and orchestration. Historical unfinished attempt statuses are retained if a process was interrupted.

## Verification and saved artifacts

Independent verification passed 25399 checks across 630 hashed artifacts and 9 completion markers. This renderer rechecks every consumed input against that verification.

Final verification (`artifacts/bcn_aux_weight_20261106/final_verification.json`); Fitting-only audit bindings (`artifacts/bcn_aux_weight_20261106/audit/audit.json`); Report provenance (`artifacts/bcn_aux_weight_20261106/report_provenance.json`).

Clean natural reference SHA256: c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f. Its longer historical budget is not the matched causal comparison. Archived v0.1 SHA256: 62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171; preserved and never used for initialization.

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| Pinned CPU fitting-gradient audit, fixed auxiliary-weight increase, exact matching, evaluation and reporting guards | 66 | True | Log (`artifacts/bcn_aux_weight_20261106/software_attempts/attempt_2.log`) |

Seed 42, Matched control (cached Nov4): Selection (`artifacts/training_error_study_20261104/seed_42/control/selection.json`); Checkpoint (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/best_finetune_model.keras`); Resumable run (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/sampling_exposure_consumed.json`).

Seed 42, Double auxiliary weight: Selection (`artifacts/bcn_aux_weight_20261106/seed_42/candidate/selection.json`); Checkpoint (`artifacts/bcn_aux_weight_20261106/seed_42/candidate/training/run_20261106_191141/best_finetune_model.keras`); Resumable run (`artifacts/bcn_aux_weight_20261106/seed_42/candidate/training/run_20261106_191141`); Configuration (`artifacts/bcn_aux_weight_20261106/seed_42/candidate/training/run_20261106_191141/run_config.json`); Consumed exposure (`artifacts/bcn_aux_weight_20261106/seed_42/candidate/training/run_20261106_191141/sampling_exposure_consumed.json`).
