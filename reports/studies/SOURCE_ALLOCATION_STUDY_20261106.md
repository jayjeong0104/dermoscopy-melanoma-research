# Source-allocation study results

The source-allocation candidate did not establish a robust development improvement. The pilot failed its original gates; conditional repeat seeds were not run.

The objective is fewer non-melanoma false alarms while preserving at least 95% melanoma sensitivity. All outcomes are reused development evidence. The published model is unchanged, and no model was automatically promoted.

Completed 2026-11-06T11:05:24-05:00 (America/New_York). Frozen experiment plan (`artifacts/source_allocation_20261106/experiment_plan.json`); Study decision (`artifacts/source_allocation_20261106/study_result.json`).

## Training-only hypothesis and exposure

Preregistered hypothesis (a hypothesis, not an established causal finding): Using recorded-lesion counts for source/class mass may reduce false alarms at preserved melanoma sensitivity compared with mixed patient-unit counts.

This next hypothesis was formulated after previous development outcomes were known. Its numerical source weights are derived deterministically from fitting metadata only; that restriction does not erase the influence of earlier development results on choosing which hypothesis to investigate.

The existing control allocates source mass using known patient counts with recorded lesion IDs as a fallback. DERM has patient identifiers, whereas HAM and BCN do not. The candidate counts recorded lesion IDs consistently when allocating source mass within each binary class. Both arms retain 25% melanoma exposure and identical patient-uniform, then lesion-uniform, then photo-uniform sampling conditional on source and class. Only source allocation changes; architecture, loss, initialization seed, preprocessing, training budget and selection rules remain matched.

This is a research choice between counting conventions, not correction of a proven software bug or estimation of clinical prevalence. DERM lesion IDs are image proxies; using a common recorded-ID basis does not make the units biologically equivalent.

| Source | Class | Images | Recorded lesion IDs | Known patients | Patient units | Images missing patient |
| --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Non-MEL | 4584 | 1462 | unavailable | 1462 | 4584 |
| DERM12345 | Non-MEL | 4604 | 4604 | 460 | 460 | 0 |
| HAM10000 | Non-MEL | 4275 | 3291 | unavailable | 3291 | 4275 |
| BCN20000 | MEL | 1346 | 252 | unavailable | 252 | 1346 |
| DERM12345 | MEL | 155 | 155 | 35 | 35 | 0 |
| HAM10000 | MEL | 527 | 294 | unavailable | 294 | 527 |

| Source | Class | Control source share | Candidate source share | Control planned draws | Candidate planned draws | Expected mass ratio |
| --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Non-MEL | 28.05% | 15.62% | 5048 | 2813 | 0.557× |
| DERM12345 | Non-MEL | 8.82% | 49.20% | 1588 | 8856 | 5.576× |
| HAM10000 | Non-MEL | 63.13% | 35.17% | 11364 | 6331 | 0.557× |
| BCN20000 | MEL | 43.37% | 35.95% | 2602 | 2157 | 0.829× |
| DERM12345 | MEL | 6.02% | 22.11% | 362 | 1326 | 3.670× |
| HAM10000 | MEL | 50.60% | 41.94% | 3036 | 2517 | 0.829× |

The candidate increases DERM negative expected exposure 5.576× and melanoma exposure 3.670×. DERM's 155 positive recorded IDs represent 35 known positive patients. Global effective patient units fall from 4609.1 to 1946.5; the maximum patient-unit probability rises from 0.000574 to 0.002382. Both other sources receive less melanoma and non-melanoma exposure. Global patient contributions are not equal or unchanged. Effective units measure sampling concentration and are not counts of independent people.

Full fitting-only allocation audit (`artifacts/source_allocation_20261106/audit/source_allocation_audit.json`); Per-image expected exposure (`artifacts/source_allocation_20261106/audit/fit_expected_exposure.csv`).

## Evaluation integrity and reused control

The seed-42 control reuses the verified November 4 completed run and cached predictions. Its scored outcomes had already been seen before this study; this is not newly blinded control inference. Its historical calibration threshold is retained. This is a matched cached-reference comparison, not contemporaneous control retraining. Verified initialization, recipe, runtime and schedule equivalence support the comparison but do not remove training randomness or historical development selection. The fresh candidate's operating policy is frozen after separate calibration and before its scored inference. This prospective ordering for the new candidate does not make the repeatedly inspected scoring cohort fresh confirmation.

Original fitting/model-selection and calibration/scoring groups are unchanged. Checkpoints are selected only on inner model-selection direct-head specificity at 95% sensitivity. Disjoint calibration groups set a 97.5% empirical sensitivity threshold; scored sensitivity must still reach 95%. For the matched arms, checkpoint and threshold selection do not use final scored labels. The natural reference was historically selected using the reused original validation cohort. Known patients and lesions remain grouped where identities permit; absent identities prevent a complete patient-independence claim.

Inference uses one 300-pixel view and sigmoid of the mean clipped direct-head image logits per recorded lesion ID. No score blending, temperature search or scored-label threshold adjustment is performed.

| Role | Source | Images | Recorded lesion IDs | Melanoma IDs | Groups | Known positive patients |
| --- | --- | --- | --- | --- | --- | --- |
| calibration | BCN20000 | 1266 | 357 | 52 | 357 | unavailable |
| calibration | DERM12345 | 941 | 941 | 31 | 101 | 8 |
| calibration | HAM10000 | 997 | 747 | 62 | 747 | unavailable |
| scored | BCN20000 | 1206 | 358 | 52 | 358 | unavailable |
| scored | DERM12345 | 1027 | 1027 | 32 | 101 | 7 |
| scored | HAM10000 | 1006 | 747 | 61 | 747 | unavailable |

The candidate must reduce false positives by at least 20% against both the matched control and natural reference, add no total melanoma misses, and improve overall and balanced accuracy. Each source must lose at most 3 percentage points of sensitivity and at most one detection, and at most 3 points of specificity. The no-extra-miss rule may be stricter than the nominal 95% sensitivity target. Failed candidates do not trigger relaxed gates or an unlimited search.

## Matched scored results, seed 42

Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC is reported as average precision (AP). A non-melanoma false positive can include another skin cancer; a negative melanoma decision is not general cancer clearance.

| Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| Recorded-lesion source mass | 98.62% | 62.66% | 16.16% | 65.10% | 80.64% | 0.4161 | 0.9066 | [[1245, 742], [2, 143]] |
| Natural reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

| Source | Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Matched control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| BCN20000 | Recorded-lesion source mass | 100.00% | 11.76% | 16.15% | 24.58% | 55.88% | 0.4282 | 0.7853 | [[36, 270], [0, 52]] |
| BCN20000 | Natural reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |
| DERM12345 | Matched control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| DERM12345 | Recorded-lesion source mass | 96.88% | 79.20% | 13.03% | 79.75% | 88.04% | 0.5647 | 0.9633 | [[788, 207], [1, 31]] |
| DERM12345 | Natural reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |
| HAM10000 | Matched control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| HAM10000 | Recorded-lesion source mass | 98.36% | 61.37% | 18.46% | 64.39% | 79.87% | 0.3567 | 0.8751 | [[421, 265], [1, 60]] |
| HAM10000 | Natural reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

Frozen thresholds: Matched control 0.1426575; Recorded-lesion source mass 0.12430384; Natural reference 0.014498811. Frozen operating policy (`artifacts/source_allocation_20261106/seed_42/frozen_operating_policy.json`).

| Comparator | FP reduction | Joint gate | Failed checks |
| --- | --- | --- | --- |
| Matched control | 8.96% | fail | false positives reduced at least 20 percent; no additional total false negatives; all source regression limits pass; BCN20000: specificity loss at most 3pp; DERM12345: recall loss at most 3pp |
| Natural reference | 1.85% | fail | false positives reduced at least 20 percent; no additional total false negatives |

| Comparator | Sensitivity change 95% CI | Specificity change 95% CI | Accuracy change 95% CI | Balanced accuracy change 95% CI | FP reduction 95% CI | Valid replicates |
| --- | --- | --- | --- | --- | --- | --- |
| Matched control | -5.26 to +3.28 pp | -4.17 to +14.42 pp | -3.81 to +13.43 pp | -2.00 to +6.85 pp | -12.58 to +30.40 % relative FP reduction | 2000 |
| Natural reference | -3.18 to +9.85 pp | -18.78 to +8.29 pp | -16.94 to +7.58 pp | -5.72 to +3.88 pp | -89.70 to +19.80 % relative FP reduction | 2000 |

The 2,000 paired group-bootstrap replicates resample calibration and scoring groups separately and refit the 97.5% threshold in each replicate. They condition on fitted models and do not capture all training variability or erase repeated development inspection. The independent verifier recomputes point metrics and checks saved bootstrap settings and bindings without independently rerunning the bootstrap intervals.

Completed seeds: 42. Unattempted conditional seeds: 137, 314. A passing pilot authorizes only matched seeds 137 and 314. Robust acceptance additionally requires every seed's sensitivity/source/no-extra-miss/accuracy guards, positive bootstrap specificity lower bounds, and mean paired FP reduction of at least 20% against both references. Repeated seeds are not additional independent patients.

Saved study decision: Pilot failed an original primary gate; conditional repeat seeds not run.

## All attempted stage candidates, budget and runtime

| Seed | Arm | Stage candidate | Best epoch | Selection specificity at 95% | Decision | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (reused Nov 4) | head | 2 | 0.6193 | not selected: lower selection specificity or frozen tie rule | de1ae8b4c9f96fceca21e13073b35a4e1af2eb527511c34cd33363d4200cd4c9 |
| 42 | Matched control (reused Nov 4) | finetune | 3 | 0.6498 | selected | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| 42 | Recorded-lesion source mass | head | 2 | 0.6041 | not selected: lower selection specificity or frozen tie rule | 4c9d705b59363910c24632bcdce29a59160ed062e0fcf0c9f045fde136f94eeb |
| 42 | Recorded-lesion source mass | finetune | 4 | 0.6233 | selected | 38ad9a57c971a659c6180983fe67980671dcb06850c35815e1c1491510e192c8 |

| Seed | Arm | Stage | Epoch | Selection specificity at 95% | Selection AP | Selection ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (reused Nov 4) | head | 1 | 0.5810 | 0.4005 | 0.8695 |
| 42 | Matched control (reused Nov 4) | head | 2 | 0.6193 | 0.4448 | 0.8843 |
| 42 | Matched control (reused Nov 4) | finetune | 1 | 0.6341 | 0.4611 | 0.8862 |
| 42 | Matched control (reused Nov 4) | finetune | 2 | 0.6442 | 0.4562 | 0.8885 |
| 42 | Matched control (reused Nov 4) | finetune | 3 | 0.6498 | 0.4726 | 0.8916 |
| 42 | Matched control (reused Nov 4) | finetune | 4 | 0.6115 | 0.4762 | 0.8868 |
| 42 | Recorded-lesion source mass | head | 1 | 0.5714 | 0.4280 | 0.8722 |
| 42 | Recorded-lesion source mass | head | 2 | 0.6041 | 0.4478 | 0.8803 |
| 42 | Recorded-lesion source mass | finetune | 1 | 0.6115 | 0.4562 | 0.8851 |
| 42 | Recorded-lesion source mass | finetune | 2 | 0.6132 | 0.4667 | 0.8891 |
| 42 | Recorded-lesion source mass | finetune | 3 | 0.5928 | 0.4630 | 0.8903 |
| 42 | Recorded-lesion source mass | finetune | 4 | 0.6233 | 0.4569 | 0.8859 |

All trained epochs and both retained stage candidates are shown. Final stage choice uses only inner model selection; scored performance does not change the selected checkpoint.

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Image draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (reused Nov 4) | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Matched control (reused Nov 4) | finetune | 4 | 4000 | 999 | 1 | 16000 |
| 42 | Recorded-lesion source mass | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Recorded-lesion source mass | finetune | 4 | 4000 | 999 | 1 | 16000 |

Each matched arm uses two head and four fine-tuning epochs, 1,000 microbatches per epoch, physical batch four and gradient accumulation four: 24,000 image draws and 1,500 nominal updates. Automatic mixed precision may skip an optimizer application after overflow; applied updates and consumed batches are reported separately. EfficientNetV2B1, LayerNorm heads, BCE without smoothing, diagnosis loss weight 0.25, and the same unknown-metadata median remain fixed.

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded elapsed minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (reused Nov 4) | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Matched control (reused Nov 4) | calibration | 1 | 2026-11-04T18:10:50-05:00 | 2026-11-04T18:15:58-05:00 | 5.23 | complete |
| 42 | Matched control (reused Nov 4) | scoring | 1 | 2026-11-04T18:20:09-05:00 | 2026-11-04T18:24:59-05:00 | 4.89 | complete |
| 42 | Recorded-lesion source mass | training | 1 | 2026-11-06T10:25:54-05:00 | 2026-11-06T10:53:33-05:00 | 28.36 | complete |
| 42 | Recorded-lesion source mass | calibration | 1 | 2026-11-06T10:53:54-05:00 | 2026-11-06T10:59:27-05:00 | 5.71 | complete |
| 42 | Recorded-lesion source mass | scoring | 1 | 2026-11-06T10:59:54-05:00 | 2026-11-06T11:04:40-05:00 | 4.91 | complete |

Newly executed recorded phase time totals 38.98 minutes; historical seed-42 control runtime is excluded. This sum excludes orchestration, verification and any unrecorded interruption gaps. Recorded elapsed durations and wall-clock timestamps are presented as saved and are not rewritten to force agreement.

| Seed | Arm | Source | Melanoma target | Consumed draws |
| --- | --- | --- | --- | --- |
| 42 | Matched control (reused Nov 4) | BCN20000 | 0 | 5048 |
| 42 | Matched control (reused Nov 4) | DERM12345 | 0 | 1588 |
| 42 | Matched control (reused Nov 4) | HAM10000 | 0 | 11364 |
| 42 | Matched control (reused Nov 4) | BCN20000 | 1 | 2602 |
| 42 | Matched control (reused Nov 4) | DERM12345 | 1 | 362 |
| 42 | Matched control (reused Nov 4) | HAM10000 | 1 | 3036 |
| 42 | Recorded-lesion source mass | BCN20000 | 0 | 2813 |
| 42 | Recorded-lesion source mass | DERM12345 | 0 | 8856 |
| 42 | Recorded-lesion source mass | HAM10000 | 0 | 6331 |
| 42 | Recorded-lesion source mass | BCN20000 | 1 | 2157 |
| 42 | Recorded-lesion source mass | DERM12345 | 1 | 1326 |
| 42 | Recorded-lesion source mass | HAM10000 | 1 | 2517 |

## Historical baseline and limits

The clean natural development reference is checkpoint c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f. Its historical run used 77,312 microbatches and checkpoint selection on the reused original validation cohort. It is an absolute development performance target; the matched cached-reference comparison holds the specified recipe fixed while changing source allocation. The shorter pilot, different sampling and selection cohort prevent attributing differences from the natural reference solely to source allocation.

The archived v0.1 release is checkpoint 62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171, with historical ancestry exposed to later validation/test images. It is not the clean natural reference and does not initialize either matched arm. Both matched arms start from ImageNet. The published checkpoint and historical artifacts are preserved.

The completed SIIM pilot and capped hard-negative pilot failed their original operating gates. Geometry screens did not support the optional resize/border experiment. Frozen-head, feature-fusion and ensemble searches are not repeated here. This study instead tests source mass calculated from fitting metadata; no SIIM images or hard-negative weights are added.

No genuinely eligible untouched independent cohort was established. Test/HIBA and protected external images were not evaluated. A new partition of previously inspected data is not fresh confirmation. Source differences, uncertain labels, incomplete identities and limited independent positive-patient support remain limits on interpretation.

The pilot candidate produced 742 false positives and 2 missed melanoma IDs. The unresolved bottleneck remains reliable separation of melanoma from non-melanoma at high sensitivity across sources. This bounded result does not isolate label uncertainty, acquisition effects, capacity or training budget as a cause, and it does not establish technological impossibility.

## Verification and reproducibility

Independent verification passed 2845 checks across 571 hashed artifacts and 10 completion markers. The report renderer rechecks the critical records it uses against those verified hashes. Independent verification (`artifacts/source_allocation_20261106/final_verification.json`).

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| WSL fitting audit, source sampling, evaluation and inference guards | 35 | True | Log (`artifacts/source_allocation_20261106/preflight_software_checks.log`) |
| WSL source-allocation driver and independent verifier | 24 | True | Log (`artifacts/source_allocation_20261106/driver_verifier_software_checks.log`) |
| Local source-allocation report checks | 9 | True | Log (`artifacts/source_allocation_20261106/report_software_checks.log`) |

Software-suite counts may overlap and must not be added as unique tests. Software checks are not predictive-performance evidence.

Study completion (`artifacts/source_allocation_20261106/study_complete.json`); Report provenance (`artifacts/source_allocation_20261106/report_provenance.json`).

Seed 42, Matched control (reused Nov 4): Selection (`artifacts/training_error_study_20261104/seed_42/control/selection.json`); Selected checkpoint (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/best_finetune_model.keras`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/sampling_exposure_consumed.json`); Resumable run artifacts (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801`); Calibration predictions (`artifacts/training_error_study_20261104/seed_42/control/calibration/predictions.csv`); Scored predictions (`artifacts/training_error_study_20261104/seed_42/control/scoring/predictions.csv`).

Seed 42, Recorded-lesion source mass: Selection (`artifacts/source_allocation_20261106/seed_42/candidate/selection.json`); Selected checkpoint (`artifacts/source_allocation_20261106/seed_42/candidate/training/run_20261106_102813/best_finetune_model.keras`); Configuration (`artifacts/source_allocation_20261106/seed_42/candidate/training/run_20261106_102813/run_config.json`); Consumed exposure (`artifacts/source_allocation_20261106/seed_42/candidate/training/run_20261106_102813/sampling_exposure_consumed.json`); Resumable run artifacts (`artifacts/source_allocation_20261106/seed_42/candidate/training/run_20261106_102813`); Calibration predictions (`artifacts/source_allocation_20261106/seed_42/candidate/calibration/predictions.csv`); Scored predictions (`artifacts/source_allocation_20261106/seed_42/candidate/scoring/predictions.csv`).
