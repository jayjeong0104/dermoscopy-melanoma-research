# Source independent sampling study results

The candidate did not establish a robust development improvement under the predefined criteria.

The pilot failed; the predefined conditional repeat seeds were not run.

The goal is fewer false positives while preserving at least 95% melanoma sensitivity. All results use repeatedly inspected development data; they do not establish independent clinical performance. No released model was replaced or published.

Completed 2026-11-06T12:53:36-05:00. Frozen plan (`artifacts/source_independence_20261106/experiment_plan.json`).

## Cause investigation and intervention

The confirmed implementation property is a source-label association in training exposure: the original sampler allocates different source shares to the melanoma and non-melanoma classes. This is not by itself proof that the model exploits source appearance, or that the association causes its diagnostic errors. The previous source-allocation intervention strengthened that association while moving false alarms in the corresponding directions. This new hypothesis was chosen after those development results were known.

The numerical candidate weights use fitting metadata only. For each source, q = 0.75 × control negative-source weight + 0.25 × control melanoma-source weight. Both classes use the same q. This makes expected melanoma exposure 25% within every source, preserves expected total source exposure, and retains the original conditional patient-to-lesion-to-photo sampler. Integer stage quotas can change a source total by one draw. Architecture, losses, initialization, preprocessing, and training budget are matched. Source identity is not required as a model input at inference.

| Recipe | Source | Non-MEL draws | MEL draws | Total draws | MEL fraction |
| --- | --- | --- | --- | --- | --- |
| candidate | BCN20000 | 5738.0 | 1913.0 | 7651.0 | 25.00% |
| candidate | DERM12345 | 1462.0 | 487.0 | 1949.0 | 24.99% |
| candidate | HAM10000 | 10800.0 | 3600.0 | 14400.0 | 25.00% |
| candidate_expected_without_integer_rounding | BCN20000 | 5737.918872882668 | 1912.639624294223 | 7650.558497176891 | 25.00% |
| candidate_expected_without_integer_rounding | DERM12345 | 1462.336974986075 | 487.44565832869165 | 1949.7826333147666 | 25.00% |
| candidate_expected_without_integer_rounding | HAM10000 | 10799.744152131258 | 3599.9147173770857 | 14399.658869508343 | 25.00% |
| control | BCN20000 | 5048.0 | 2602.0 | 7650.0 | 34.01% |
| control | DERM12345 | 1588.0 | 362.0 | 1950.0 | 18.56% |
| control | HAM10000 | 11364.0 | 3036.0 | 14400.0 | 21.08% |
| historical_recorded_lesion_allocation | BCN20000 | 2813.0 | 2157.0 | 4970.0 | 43.40% |
| historical_recorded_lesion_allocation | DERM12345 | 8856.0 | 1326.0 | 10182.0 | 13.02% |
| historical_recorded_lesion_allocation | HAM10000 | 6331.0 | 2517.0 | 8848.0 | 28.45% |

| Recipe | Source-only ROC AUC | Source-only AP | Mutual information bits |
| --- | --- | --- | --- |
| candidate | 0.5000 | 0.2500 | 0.0000 |
| candidate_expected_without_integer_rounding | 0.5000 | 0.2500 | 0.0000 |
| control | 0.5799 | 0.2920 | 0.0144 |
| historical_recorded_lesion_allocation | 0.6659 | 0.3532 | 0.0524 |

Source-only metrics above predict training-draw labels from dataset identity alone. They are sampler descriptions, not measured diagnostic performance of the image model.

Fitting-only metadata and OOF error audit (`artifacts/source_independence_20261106/audit/source_independence_audit.json`). OOF predictions exclude the scored fitting groups from model fitting and checkpoint selection, but have already been inspected in development. Diagnosis-standardized differences remain associations: acquisition, case difficulty, uncertain labels and incomplete patient identities are not causally separated by this audit.

| Source | Shared-diagnosis negative IDs | Raw OOF FPR | Diagnosis-standardized OOF FPR |
| --- | --- | --- | --- |
| BCN20000 | 1400 | 73.79% | 78.20% |
| DERM12345 | 4477 | 22.20% | 25.77% |
| HAM10000 | 3291 | 30.05% | 30.17% |

The same pooled diagnosis weights are applied to AK, BCC, BKL, DF, NV, VASC. These are descriptive fitting-only error rates from two different fold models and their saved thresholds, not final-model sensitivity or specificity.

The mapping audit found 0 binary-target/diagnosis disagreements among 15491 fitting images. Consistent encoding does not establish clinical label correctness.

The historical OOF audit missed 74 of 701 melanoma IDs, giving 89.44% descriptive sensitivity. That audit did not meet the 95% target; it supplies diagnostic evidence for this experiment, not a successful model result.

## Evaluation rules

The seed-42 matched control reuses its verified November 4 checkpoint and cached predictions. Its outcomes were already known, so this is not a newly blinded or contemporaneously trained control. Fresh matched repeat pairs, if authorized by all pilot gates, use seeds 137 and 314. All matched models start from ImageNet; no historical project checkpoint initializes them.

Fitting, inner checkpoint selection, calibration and scoring groups retain their established identities. Checkpoint selection uses inner direct-head specificity at 95% sensitivity. Separate calibration fixes a 97.5% empirical sensitivity threshold before fresh scored inference. The same 300-pixel single-view recipe aggregates image scores as sigmoid of the mean clipped logits per recorded lesion ID. There is no scored-label threshold adjustment, source-specific threshold, ensemble or score-blending search.

Acceptance requires at least 20% fewer false positives against both matched control and natural reference, at least 95% scored sensitivity, no additional total misses, and higher overall and balanced accuracy. Each source may lose at most 3 percentage points of sensitivity and one detection, and at most 3 points of specificity. No-extra-miss acceptance is stricter than the nominal 95% sensitivity target. Failed experiments retain these rules.

## Scored development results

Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC is average precision (AP). Non-melanoma includes some other skin cancers; this binary task does not determine whether a lesion is harmless.

### Seed 42

| Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| Source independent sampling | 99.31% | 59.03% | 15.03% | 61.77% | 79.17% | 0.4001 | 0.8910 | [[1173, 814], [1, 144]] |
| Clean natural reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

| Source | Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Matched control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| BCN20000 | Source independent sampling | 98.08% | 13.73% | 16.19% | 25.98% | 55.90% | 0.4268 | 0.7820 | [[42, 264], [1, 51]] |
| BCN20000 | Clean natural reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |
| DERM12345 | Matched control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| DERM12345 | Source independent sampling | 100.00% | 71.06% | 10.00% | 71.96% | 85.53% | 0.4711 | 0.9281 | [[707, 288], [0, 32]] |
| DERM12345 | Clean natural reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |
| HAM10000 | Matched control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| HAM10000 | Source independent sampling | 100.00% | 61.81% | 18.89% | 64.93% | 80.90% | 0.3536 | 0.8708 | [[424, 262], [0, 61]] |
| HAM10000 | Clean natural reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

Frozen thresholds: Matched control 0.1426575; Source independent sampling 0.2562563; Clean natural reference 0.014498811.

| Reference | FP reduction | All gates pass | Failed gates |
| --- | --- | --- | --- |
| Matched control | 0.12% | False | false_positives_reduced_at_least_20_percent; no_additional_total_false_negatives; overall_accuracy_strictly_higher; balanced_accuracy_strictly_higher |
| Clean natural reference | -7.67% | False | false_positives_reduced_at_least_20_percent; overall_accuracy_strictly_higher; balanced_accuracy_strictly_higher; all_source_regression_limits_pass; DERM12345: specificity_loss_at_most_3pp |

| Reference | Sensitivity change 95% CI | Specificity change 95% CI | Accuracy change 95% CI | Balanced accuracy change 95% CI | FP reduction 95% CI |
| --- | --- | --- | --- | --- | --- |
| Matched control | -8.21 to +3.42 pp | -19.83 to +6.08 pp | -18.47 to +5.32 pp | -9.42 to +1.54 pp | -52.64 to +14.85 % relative reduction |
| Clean natural reference | -7.59 to +10.68 pp | -34.82 to +7.31 pp | -31.72 to +6.65 pp | -13.32 to +2.70 pp | -152.76 to +18.54 % relative reduction |

Intervals use 2,000 paired group-bootstrap replicates, separately resampling calibration and scoring groups and refitting the fixed calibration rule. They condition on fitted models, omit full training and adaptive research variation, and cannot turn reused development data into independent confirmation. The verifier recomputes point metrics and checks interval bindings without independently rerunning the bootstrap.

Completed seeds: [42]. Unattempted conditional seeds: [137, 314].

## Attempted models and reproducibility

| Seed | Arm | Stage | Best epoch | Selection specificity at 95% | Decision | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached) | head | 2 | 0.6193 | not selected | de1ae8b4c9f96fceca21e13073b35a4e1af2eb527511c34cd33363d4200cd4c9 |
| 42 | Matched control (cached) | finetune | 3 | 0.6498 | selected | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| 42 | Source independent sampling | head | 2 | 0.6215 | selected | b22a484cdf602929fcdb1a249edbb9f666f10e2ec729f0d0f7c23c3d8f9547d3 |
| 42 | Source independent sampling | finetune | 1 | 0.6137 | not selected | 9eb8b887fa73cc1f0a438ab84e9ff234e6e0ff58b45f6f0fa6e4aa073904b950 |

| Seed | Arm | Stage | Epoch | Selection specificity at 95% | Selection AP | Selection ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached) | head | 1 | 0.5810104529616724 | 0.4005220564356254 | 0.8695343497613341 |
| 42 | Matched control (cached) | head | 2 | 0.6193379790940766 | 0.4448355334153018 | 0.8843376769853578 |
| 42 | Matched control (cached) | finetune | 1 | 0.6341463414634146 | 0.4610683487931911 | 0.8861553644438179 |
| 42 | Matched control (cached) | finetune | 2 | 0.644163763066202 | 0.4561704672769252 | 0.888524400314193 |
| 42 | Matched control (cached) | finetune | 3 | 0.6498257839721254 | 0.4726197281261533 | 0.8916008741012267 |
| 42 | Matched control (cached) | finetune | 4 | 0.6114982578397212 | 0.4761728001946728 | 0.8868149684799903 |
| 42 | Source independent sampling | head | 1 | 0.6049651567944251 | 0.386691637168558 | 0.8639403033171538 |
| 42 | Source independent sampling | head | 2 | 0.6215156794425087 | 0.4389039390594094 | 0.8842294213611005 |
| 42 | Source independent sampling | finetune | 1 | 0.6136759581881533 | 0.4586833101927883 | 0.8808155928380094 |
| 42 | Source independent sampling | finetune | 2 | 0.5875435540069687 | 0.4431071661999479 | 0.8793730237054641 |
| 42 | Source independent sampling | finetune | 3 | 0.5853658536585366 | 0.4593002811057499 | 0.880981752633381 |
| 42 | Source independent sampling | finetune | 4 | 0.5662020905923345 | 0.464734325144836 | 0.8797607298946648 |

| Seed | Arm | Stage | Microbatches | Applied updates | Skipped updates | Image draws |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached) | head | 2000 | 500 | 0 | 8000 |
| 42 | Matched control (cached) | finetune | 4000 | 999 | 1 | 16000 |
| 42 | Source independent sampling | head | 2000 | 500 | 0 | 8000 |
| 42 | Source independent sampling | finetune | 4000 | 999 | 1 | 16000 |

Each run uses two head and four fine-tuning epochs, 1,000 microbatches per epoch, batch four and gradient accumulation four: 24,000 image draws and 1,500 nominal updates. Mixed-precision overflow can skip an update; consumed batches and actual optimizer applications are reported separately.

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached) | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Matched control (cached) | calibration | 1 | 2026-11-04T18:10:50-05:00 | 2026-11-04T18:15:58-05:00 | 5.23 | complete |
| 42 | Matched control (cached) | scoring | 1 | 2026-11-04T18:20:09-05:00 | 2026-11-04T18:24:59-05:00 | 4.89 | complete |
| 42 | Source independent sampling | training | 1 | 2026-11-06T12:14:28-05:00 | 2026-11-06T12:42:23-05:00 | 28.78 | complete |
| 42 | Source independent sampling | calibration | 1 | 2026-11-06T12:42:41-05:00 | 2026-11-06T12:47:45-05:00 | 5.23 | complete |
| 42 | Source independent sampling | scoring | 1 | 2026-11-06T12:48:11-05:00 | 2026-11-06T12:52:53-05:00 | 4.86 | complete |

New recorded training/inference phase time totals 38.86 minutes, excluding cached control time and orchestration.

| Seed | Arm | Source | Melanoma target | Consumed draws |
| --- | --- | --- | --- | --- |
| 42 | Matched control (cached) | BCN20000 | 0 | 5048 |
| 42 | Matched control (cached) | DERM12345 | 0 | 1588 |
| 42 | Matched control (cached) | HAM10000 | 0 | 11364 |
| 42 | Matched control (cached) | BCN20000 | 1 | 2602 |
| 42 | Matched control (cached) | DERM12345 | 1 | 362 |
| 42 | Matched control (cached) | HAM10000 | 1 | 3036 |
| 42 | Source independent sampling | BCN20000 | 0 | 5738 |
| 42 | Source independent sampling | DERM12345 | 0 | 1462 |
| 42 | Source independent sampling | HAM10000 | 0 | 10800 |
| 42 | Source independent sampling | BCN20000 | 1 | 1913 |
| 42 | Source independent sampling | DERM12345 | 1 | 487 |
| 42 | Source independent sampling | HAM10000 | 1 | 3600 |

## Interpretation and remaining limits

This experiment tests one sampler mechanism. Even a passing result would not establish a single exclusive cause, while a failure would reject this intervention under the tested budget without proving technological impossibility. Source acquisition, difficulty and label quality remain entangled in the available data. Medical labels were not changed without adjudication.

The clean natural reference used a substantially longer training budget and historical reused-validation selection; it is an absolute development benchmark rather than the causally matched control. Its checkpoint SHA256 is c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f. The archived v0.1 checkpoint 62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171 belongs to the historical exposed lineage and initializes neither matched arm. Failed SIIM diversity, capped hard-negative exposure, recorded-lesion source allocation, frozen-head, fusion and ensemble studies remain failures under their own rules.

Known patients and lesions remain grouped where identifiers permit. HAM and BCN patient identifiers are missing, and DERM lesion IDs include image proxies. No genuinely eligible untouched independent cohort was established; no test/HIBA or protected external images were evaluated.

## Verification

Independent saved-artifact verification passed 3537 checks across 575 hashes and 10 completion markers.

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| Pinned WSL audit, driver, verifier, report, sampling and evaluation guards | 71 | True | Log (`artifacts/source_independence_20261106/software_checks.log`) |

Suite counts may overlap; software checks are not evidence of predictive improvement.

Final verification (`artifacts/source_independence_20261106/final_verification.json`); Report provenance (`artifacts/source_independence_20261106/report_provenance.json`).

Seed 42, Matched control (cached): Selected checkpoint (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/best_finetune_model.keras`); Resumable run (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Calibration predictions (`artifacts/training_error_study_20261104/seed_42/control/calibration/predictions.csv`); Scored predictions (`artifacts/training_error_study_20261104/seed_42/control/scoring/predictions.csv`).

Seed 42, Source independent sampling: Selected checkpoint (`artifacts/source_independence_20261106/seed_42/candidate/training/run_20261106_121644/best_head_model.keras`); Resumable run (`artifacts/source_independence_20261106/seed_42/candidate/training/run_20261106_121644`); Configuration (`artifacts/source_independence_20261106/seed_42/candidate/training/run_20261106_121644/run_config.json`); Calibration predictions (`artifacts/source_independence_20261106/seed_42/candidate/calibration/predictions.csv`); Scored predictions (`artifacts/source_independence_20261106/seed_42/candidate/scoring/predictions.csv`).
