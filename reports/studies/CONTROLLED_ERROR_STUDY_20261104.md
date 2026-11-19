# Training error audit and controlled experiment results

The controlled candidate did not establish a robust development improvement. The pilot failed its original gates, so the two conditional repeat seeds were not run.

The objective is fewer non-melanoma false alarms while preserving at least 95% melanoma sensitivity. All scored results remain reused development evidence. The published model is unchanged; no independent confirmation or automatic promotion follows from this study.

Completed 2026-11-04T18:29:34-05:00 (America/New_York). Frozen experiment plan (`artifacts/training_error_study_20261104/experiment_plan.json`); Study decision (`artifacts/training_error_study_20261104/study_result.json`).

## Training only error audit

Two fresh ImageNet B1 image models scored complementary held-out training groups. Each scored group was excluded from both fitting and checkpoint selection for its prediction model. The audit covered 15,491 verified images and 10,058 recorded lesion IDs. The audit's inner selection data also supplied its descriptive operating threshold; these audit counts are not a separately calibrated confirmation result.

Across the held-out audit predictions, melanoma sensitivity was 89.44%: 627 of 701 melanoma IDs were detected and 74 were missed. Specificity was 66.40%. The audit did not meet the 95% melanoma sensitivity target. Passing the audit's candidate-selection gate supports testing an error-reduction hypothesis; it is not a declaration that the predictive-performance target was achieved.

Nevi and benign keratoses accounted for 2,243 of 3,144 audit false positives (71.34%). They also made up 7,817 of 9,357 non-melanoma IDs (83.54%). Their pooled false-positive rate was 2,243/7,817 (28.69%), compared with 901/1,540 (58.51%) for the remaining non-melanoma diagnoses. These counts identify a high-volume error target. They do not establish that these diagnoses are disproportionately error-prone as a pooled group, or that inadequate training exposure caused the errors.

| Diagnosis | Non melanoma IDs | False positives | False positive rate |
| --- | --- | --- | --- |
| NV | 7106 | 1809 | 25.46% |
| BKL | 711 | 434 | 61.04% |

The predefined audit gate passed, identifying 1,561 eligible lesion IDs for capped extra exposure.

| Audit gate | Passed |
| --- | --- |
| useful within source ranking in both folds | True |
| sufficient false positives | True |
| lookalikes explain overall false positives | True |
| lookalikes explain multiple sources | True |

| Source | False positives | NV or BKL false positives | Fraction | Concentration gate |
| --- | --- | --- | --- | --- |
| BCN20000 | 1086 | 634 | 58.38% | True |
| DERM12345 | 1069 | 822 | 76.89% | True |
| HAM10000 | 989 | 787 | 79.58% | True |

| Source | NV and BKL negatives / all negatives | NV and BKL FP / all FP | NV and BKL false positive rate | Other false positive rate |
| --- | --- | --- | --- | --- |
| BCN20000 | 784/1,462 (53.63%) | 634/1,086 (58.38%) | 80.87% | 66.67% |
| DERM12345 | 4,094/4,604 (88.92%) | 822/1,069 (76.89%) | 20.08% | 48.43% |
| HAM10000 | 2,939/3,291 (89.30%) | 787/989 (79.58%) | 26.78% | 57.39% |

| Audit fold | Source | Melanoma IDs | Non melanoma IDs | Sensitivity | Specificity | AP | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | BCN20000 | 126 | 731 | 95.24% | 24.90% | 0.5159 | 0.8120 |
| 0 | DERM12345 | 81 | 2016 | 79.01% | 72.42% | 0.3702 | 0.8480 |
| 0 | HAM10000 | 147 | 1645 | 90.48% | 68.88% | 0.4168 | 0.8763 |
| 1 | BCN20000 | 126 | 731 | 94.44% | 26.54% | 0.4431 | 0.7751 |
| 1 | DERM12345 | 74 | 2588 | 91.89% | 80.18% | 0.3553 | 0.9420 |
| 1 | HAM10000 | 147 | 1646 | 83.67% | 71.02% | 0.3896 | 0.8609 |

Audit predictions come from different fold models. Their source/fold metrics support candidate selection and are not directly comparable with the final model's calibrated scoring results. Labels were not changed or clinically re-adjudicated. A separate training-only review queue preserves difficult examples for expert assessment. Full audit and geometry associations (`artifacts/training_error_study_20261104/audit/audit_report.json`); Training review queue (`artifacts/training_error_study_20261104/audit/training_expert_review_queue.csv`).

| Geometry screen | Sources consistent across folds | Association screen passed |
| --- | --- | --- |
| high dark | BCN20000 | False |
| high border dark | BCN20000 | False |
| non square | none | False |

Geometry associations are descriptive. They neither establish a causal shortcut nor prove that cropping preserves lesion context. No crop, aspect-ratio or architecture search was launched.

## Selected intervention and prior failures

Preregistered hypothesis (not established by this study): A modest increase in exposure to non-melanoma lookalikes identified by training-only held-out-group image models improves specificity at preserved melanoma sensitivity.

Both arms use the same base images, fresh ImageNet initialization, losses, architecture, preprocessing, budget and unknown-metadata policy. The candidate changes only eligible negative-lesion allocation: audited weights of 1 or 2, at most 20% of each source's negative lesions, restricted to known NV/BKL diagnoses. Source/class draw counts and melanoma draws remain fixed. Expected patient and lesion contributions can rise by at most twofold; patient allocations are not identical after weighting. Unavailable auxiliary diagnoses remain masked.

The September hard-negative experiment failed under its original criteria: 1,104 and 1,111 false positives versus its historical baseline's 1,071 at 95.17% same-validation sensitivity. It mined scores from the exposed historical checkpoint. The current hypothesis uses held-out-group predictions from fresh image models and separate selection/calibration/scoring roles. That methodological difference justifies the controlled test; it does not reclassify the old failure or guarantee success. [Historical hard-negative result](TARGETED_RECOVERY.md).

| Alternative | Reason not repeated |
| --- | --- |
| geometry | Descriptive association alone does not establish context-preserving intervention; no automatic fallback. |
| more siim | The completed matched SIIM pilot failed its original gates; not repeated. |
| frozen heads or ensembles | Earlier searches failed operating criteria; not repeated. |

## Evaluation rules

The original fitting/selection and calibration/scoring groups are unchanged. Checkpoints are selected only by direct-head specificity at 95% sensitivity on the inner model-selection cohort. Separate calibration groups set an empirical 97.5% sensitivity threshold for each model. Thresholds are frozen before scored inference. The candidate must detect at least 95% of scored melanomas, add no total misses, reduce false positives by at least 20%, and improve overall and balanced accuracy against both references. Each source may lose at most 3 percentage points of sensitivity and at most one detection, with at most a 3-point specificity loss. Thus the no-extra-miss rule can be stricter than the nominal 95% target.

The natural reference is an absolute performance target with a longer historical training budget and reused-validation checkpoint selection. Only the new matched control isolates this intervention. Predictions use one 300-pixel view, the direct melanoma head and sigmoid of mean clipped image logits per recorded lesion ID. The unchanged SIIM-study evaluator is reused with an internal candidate-column alias; this experiment adds no SIIM images.

| Role | Source | Images | Recorded lesion IDs | Melanoma IDs | Groups | Known positive patients |
| --- | --- | --- | --- | --- | --- | --- |
| calibration | BCN20000 | 1266 | 357 | 52 | 357 | unavailable |
| calibration | DERM12345 | 941 | 941 | 31 | 101 | 8 |
| calibration | HAM10000 | 997 | 747 | 62 | 747 | unavailable |
| scored | BCN20000 | 1206 | 358 | 52 | 358 | unavailable |
| scored | DERM12345 | 1027 | 1027 | 32 | 101 | 7 |
| scored | HAM10000 | 1006 | 747 | 61 | 747 | unavailable |

## Matched scored results seed 42

Confusion matrices are [[TN, FP], [FN, TP]]. A non-melanoma false positive can include another type of skin cancer. PR-AUC is reported as average precision (AP).

| Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| Capped hard negatives | 98.62% | 59.69% | 15.15% | 62.34% | 79.15% | 0.4225 | 0.9072 | [[1186, 801], [2, 143]] |
| Natural reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

| Source | Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Matched control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| BCN20000 | Capped hard negatives | 100.00% | 16.67% | 16.94% | 28.77% | 58.33% | 0.4202 | 0.8039 | [[51, 255], [0, 52]] |
| BCN20000 | Natural reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |
| DERM12345 | Matched control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| DERM12345 | Capped hard negatives | 93.75% | 70.45% | 9.26% | 71.18% | 82.10% | 0.5172 | 0.9552 | [[701, 294], [2, 30]] |
| DERM12345 | Natural reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |
| HAM10000 | Matched control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| HAM10000 | Capped hard negatives | 100.00% | 63.27% | 19.49% | 66.27% | 81.63% | 0.3734 | 0.8844 | [[434, 252], [0, 61]] |
| HAM10000 | Natural reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

Frozen thresholds: Matched control 0.1426575; Capped hard negatives 0.16384509; Natural reference 0.014498811.

## Acceptance and uncertainty

| Seed | Comparator | False positive reduction | Gate | Failed checks |
| --- | --- | --- | --- | --- |
| 42 | Matched control | 1.72% | fail | false positives reduced at least 20 percent; no additional total false negatives; balanced accuracy strictly higher; all source regression limits pass; DERM12345: recall loss at most 3pp; DERM12345: extra false negatives at most one |
| 42 | Natural reference | -5.95% | fail | false positives reduced at least 20 percent; no additional total false negatives; overall accuracy strictly higher; balanced accuracy strictly higher; all source regression limits pass; DERM12345: recall loss at most 3pp; DERM12345: specificity loss at most 3pp |

| Seed | Comparator | Sensitivity change 95% CI | Specificity change 95% CI | Accuracy change 95% CI | Balanced accuracy change 95% CI | Replicates |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | -5.33 to +2.50 pp | -10.57 to +8.72 pp | -9.85 to +7.86 pp | -5.13 to +3.08 pp | 2000 |
| 42 | Natural reference | -5.04 to +10.46 pp | -25.68 to +9.78 pp | -23.69 to +8.85 pp | -11.75 to +4.00 pp | 2000 |

The 2,000 paired group-bootstrap replicates independently resample calibration and scoring groups and refit each threshold. Intervals condition on fitted models; they do not erase repeated development inspection or fully describe training variability. The report renderer independently recomputes point metrics, decisions and gates; it verifies saved bootstrap artifacts without independently rerunning all bootstrap replicates.

Completed seeds: 42. Unattempted conditional seeds: 137, 314. Full decision (`artifacts/training_error_study_20261104/study_result.json`).

## Runtime and training exposure

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Best epoch | Selection specificity | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | head | 2 | 2000 | 500 | 0 | 2 | 0.6193 | False |
| 42 | Matched control | finetune | 4 | 4000 | 999 | 1 | 3 | 0.6498 | True |
| 42 | Capped hard negatives | head | 2 | 2000 | 500 | 0 | 2 | 0.6084 | False |
| 42 | Capped hard negatives | finetune | 4 | 4000 | 999 | 1 | 3 | 0.6629 | True |

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded elapsed minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Matched control | calibration | 1 | 2026-11-04T18:10:50-05:00 | 2026-11-04T18:15:58-05:00 | 5.23 | complete |
| 42 | Matched control | scoring | 1 | 2026-11-04T18:20:09-05:00 | 2026-11-04T18:24:59-05:00 | 4.89 | complete |
| 42 | Capped hard negatives | training | 1 | 2026-11-04T17:43:09-05:00 | 2026-11-04T18:10:44-05:00 | 28.13 | complete |
| 42 | Capped hard negatives | calibration | 1 | 2026-11-04T18:16:00-05:00 | 2026-11-04T18:20:05-05:00 | 4.16 | complete |
| 42 | Capped hard negatives | scoring | 1 | 2026-11-04T18:25:00-05:00 | 2026-11-04T18:29:09-05:00 | 4.15 | complete |

Recorded elapsed minutes are the saved elapsed_seconds divided by 60. Elapsed durations use time.monotonic(); start and finish timestamps use the wall clock. The saved clocks differ slightly. Both durations and timestamps are reported as recorded; neither is rewritten to force agreement.

| Seed | Arm | Source | Melanoma target | Consumed draws |
| --- | --- | --- | --- | --- |
| 42 | Matched control | BCN20000 | 0 | 5048 |
| 42 | Matched control | DERM12345 | 0 | 1588 |
| 42 | Matched control | HAM10000 | 0 | 11364 |
| 42 | Matched control | BCN20000 | 1 | 2602 |
| 42 | Matched control | DERM12345 | 1 | 362 |
| 42 | Matched control | HAM10000 | 1 | 3036 |
| 42 | Capped hard negatives | BCN20000 | 0 | 5048 |
| 42 | Capped hard negatives | DERM12345 | 0 | 1588 |
| 42 | Capped hard negatives | HAM10000 | 0 | 11364 |
| 42 | Capped hard negatives | BCN20000 | 1 | 2602 |
| 42 | Capped hard negatives | DERM12345 | 1 | 362 |
| 42 | Capped hard negatives | HAM10000 | 1 | 3036 |

Each arm consumes 24,000 image draws across two head and four fine-tuning epochs, with batch size 4 and accumulation 4. Automatic mixed precision may skip an optimizer update after overflow; consumed batches and applied updates are recorded separately. EfficientNetV2B1, LayerNorm heads, BCE without label smoothing, auxiliary diagnosis weight 0.25, and the shared unknown-metadata median remain matched. Exact configurations and runtime versions (`artifacts/training_error_study_20261104/experiment_plan.json`).

| Audit phase | Started Eastern | Finished Eastern | Recorded elapsed minutes | Status |
| --- | --- | --- | --- | --- |
| fold_0_oof | 2026-11-04T16:28:07-05:00 | 2026-11-04T16:35:53-05:00 | 8.01 | complete |
| fold_0_selection | 2026-11-04T16:24:28-05:00 | 2026-11-04T16:28:06-05:00 | 3.74 | complete |
| fold_0_training | 2026-11-04T15:59:55-05:00 | 2026-11-04T16:24:23-05:00 | 25.11 | complete |
| fold_1_oof | 2026-11-04T17:01:12-05:00 | 2026-11-04T17:11:02-05:00 | 10.15 | complete |
| fold_1_selection | 2026-11-04T16:57:41-05:00 | 2026-11-04T17:01:11-05:00 | 3.63 | complete |
| fold_1_training | 2026-11-04T16:35:55-05:00 | 2026-11-04T16:57:35-05:00 | 22.38 | complete |

## Interpretation and remaining limitations

The pilot candidate produced 801 false positives and 2 missed melanoma IDs. Its lowest source specificity was BCN20000 at 16.67%. This bounded negative result leaves discrimination of non-melanoma lookalikes at high sensitivity as an unresolved bottleneck. It does not isolate label uncertainty, acquisition effects, model capacity or training budget as the cause, and it does not establish technological impossibility.

Known patients and recorded lesions remain grouped, but HAM/BCN patient identities are incomplete and DERM lesion IDs are image proxies. Recorded lesion support must therefore be interpreted alongside the known patient counts above. No eligible untouched external confirmation cohort was established; test/HIBA and protected external images were not evaluated.

## Reproducibility and verification

| Checkpoint | SHA256 |
| --- | --- |
| Natural reference | c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f |
| Seed 42 Matched control | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| Seed 42 Capped hard negatives | 579380a7637e247b239e1228de17761e3d411721714f42fd77bbe27a2a667abe |

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| WSL audit and study regression checks | 66 | True | Log (`artifacts/training_error_study_20261104/audit_software_checks.log`) |
| WSL final main-study chronology and sampler checks | 19 | True | Log (`artifacts/training_error_study_20261104/main_software_checks.log`) |
| Local report verification and rendering checks | 7 | True | Log (`artifacts/training_error_study_20261104/report_software_checks.log`) |
| Independent verifier checks | 9 | True | Log (`artifacts/training_error_study_20261104/verifier_software_checks.log`) |
| Final report including audit sensitivity disclosure | 8 | True | Log (`artifacts/training_error_study_20261104/report_final_software_checks.log`) |
| Report audit denominator and error-rate disclosure checks | 11 | True | Log (`artifacts/training_error_study_20261104/report_denominator_software_checks.log`) |
| Final report hypothesis and recorded-clock disclosure checks | 12 | True | Log (`artifacts/training_error_study_20261104/report_final_qa_software_checks.log`) |

Counts describe this execution; later overlapping suites are not additive unique test counts. Tests include synthetic guard/correctness cases; actual run evidence is verified separately.

Artifact completion (`artifacts/training_error_study_20261104/study_complete.json`); Report provenance (`artifacts/training_error_study_20261104/report_provenance.json`).

Seed 42, Matched control: Selection (`artifacts/training_error_study_20261104/seed_42/control/selection.json`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/sampling_exposure_consumed.json`); Training completion (`artifacts/training_error_study_20261104/seed_42/control/training_complete.json`); Calibration predictions (`artifacts/training_error_study_20261104/seed_42/control/calibration/predictions.csv`); Scored predictions (`artifacts/training_error_study_20261104/seed_42/control/scoring/predictions.csv`).

Seed 42, Capped hard negatives: Selection (`artifacts/training_error_study_20261104/seed_42/candidate/selection.json`); Configuration (`artifacts/training_error_study_20261104/seed_42/candidate/training/run_20261104_174544/run_config.json`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/candidate/training/run_20261104_174544/sampling_exposure_consumed.json`); Training completion (`artifacts/training_error_study_20261104/seed_42/candidate/training_complete.json`); Calibration predictions (`artifacts/training_error_study_20261104/seed_42/candidate/calibration/predictions.csv`); Scored predictions (`artifacts/training_error_study_20261104/seed_42/candidate/scoring/predictions.csv`).
