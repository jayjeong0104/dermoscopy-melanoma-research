**Bounded MILK10k diversity study — November 7, 2026**

The fixed MILK candidate was rejected under the predefined rules.

These are reused development cohorts. No independent clinical confirmation or released-model replacement follows.

Completed 2026-11-07T18:42:51-05:00. Frozen plan (`artifacts/milk_diversity_20261107/experiment_plan.json`); Decision (`artifacts/milk_diversity_20261107/study_result.json`).

**Hypothesis and controlled change**

Reviewed, histopathology-confirmed primary-cutaneous MILK dermoscopy may add discrimination of melanoma lookalikes absent from prior SIIM addition. A fixed diagnosis-matched25% substitution tests source diversity while preserving realized class and diagnosis exposure.

Start from each matched control draw schedule and replace exactly 25% of each binary-class stage budget with eligible MILK images of the same diagnosis. Largest-remainder allocation across supported source/diagnosis strata preserves every binary/diagnosis position; UNKNOWN control draws remain unchanged. No replacement-fraction search was run.

Architecture, preprocessing, losses, augmentation, optimizer, metadata policy and training budget are matched. Both models initialize from fresh ImageNet EfficientNetV2-B1 weights. Seed 42 reuses the verified completed clean control; the natural reference has a longer training budget and serves as an additional absolute comparator. Archived v0.1 is not an initialization or valid confirmation reference.

Quality review excludes overlap flags, altered images, non-histopathology or unresolved binary labels, metastatic melanoma from this primary-lesion pilot, and unsupported auxiliary diagnoses from this diagnosis-matched intervention. Original labels/masks and exclusion reasons remain preserved. Brightness, contrast and blur flags alone are not grounds to discard difficult cases. Missing MILK patient identifiers prevent a complete patient-independence claim.

Quality review and eligibility evidence (`artifacts/milk_diversity_20261107/quality/quality_complete.json`).

**Frozen evaluation and stopping rules**

The selected checkpoint must strictly improve inner specificity at 95% sensitivity before new calibration/scoring inference. Separate calibration groups set a global 97.5%-recall threshold before scoring. Acceptance requires at least 95% scored melanoma sensitivity, no additional total misses, at least 20% fewer false positives versus both matched control and natural reference, higher accuracy and balanced accuracy, source sensitivity/specificity losses no worse than 3 percentage points and at most one extra source miss, and strictly higher BCN specificity. A passing pilot triggers exactly seeds 137 and 314; no other candidate or seed search is allowed.

Completed seeds: 42. Unattempted seeds: 137, 314.

Decision reason: Pilot failed an original scored primary gate or the additional BCN-specificity gate; conditional repeats not run.

**Seed 42: matched training and checkpoint selection**

| Arm | New training | Selected checkpoint | Stage/epoch | Consumed image draws | Training attempts |
| --- | --- | --- | --- | --- | --- |
| control | False | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f | finetune / 3 | 24000 | 1 |
| candidate | True | db019c10fde4e7287e11d528e09467447786ac3ce4d9348c1a218f1d13d7d238 | finetune / 1 | 24000 | 1 |

Selected-epoch aggregate inner metrics (selection-biased):

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 95.38% | 64.98% | 17.03% | 67.11% | 80.18% | 0.4726 | 0.8916 | [[1492, 804], [8, 165]] |
| candidate | 95.38% | 68.03% | 18.35% | 69.95% | 81.70% | 0.4462 | 0.8932 | [[1562, 734], [8, 165]] |

Separate scored development cohort at frozen calibration thresholds: {'control': 0.1426575, 'candidate': 0.12916327, 'natural_reference': 0.014498811}.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| candidate | 98.62% | 58.48% | 14.77% | 61.21% | 78.55% | 0.4085 | 0.8951 | [[1162, 825], [2, 143]] |
| natural_reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

Scored source: BCN20000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| candidate | 100.00% | 9.48% | 15.81% | 22.63% | 54.74% | 0.4229 | 0.7813 | [[29, 277], [0, 52]] |
| natural_reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |

Scored source: DERM12345.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| candidate | 93.75% | 71.86% | 9.68% | 72.54% | 82.80% | 0.4749 | 0.9252 | [[715, 280], [2, 30]] |
| natural_reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |

Scored source: HAM10000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| candidate | 100.00% | 60.93% | 18.54% | 64.12% | 80.47% | 0.3588 | 0.8764 | [[418, 268], [0, 61]] |
| natural_reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

| Comparator | FP reduction | Passed | Failed gates |
| --- | --- | --- | --- |
| control | -1.23% | False | false_positives_reduced_at_least_20_percent, no_additional_total_false_negatives, overall_accuracy_strictly_higher, balanced_accuracy_strictly_higher, all_source_regression_limits_pass |
| natural_reference | -9.13% | False | false_positives_reduced_at_least_20_percent, no_additional_total_false_negatives, overall_accuracy_strictly_higher, balanced_accuracy_strictly_higher, all_source_regression_limits_pass |

Paired group bootstrap; calibration and scoring groups resampled separately; thresholds refitted at 97.5% within every replicate.

| Comparator | Metric | Paired 95% interval |
| --- | --- | --- |
| control | sensitivity_change | -5.15 to +3.31 pp |
| control | specificity_change | -13.55 to +3.98 pp |
| control | accuracy_change | -12.63 to +3.56 pp |
| control | balanced_accuracy_change | -6.73 to +1.24 pp |
| control | false_positive_reduction_fraction | -26.61 to +10.31 % |
| natural_reference | sensitivity_change | -4.84 to +10.29 pp |
| natural_reference | specificity_change | -26.85 to +6.68 pp |
| natural_reference | accuracy_change | -25.13 to +5.95 pp |
| natural_reference | balanced_accuracy_change | -13.22 to +2.33 pp |
| natural_reference | false_positive_reduction_fraction | -111.91 to +15.95 % |

**Interpretation and limits**

This single fixed diversity intervention did not meet the predefined improvement requirements. The negative result does not establish a technological ceiling or prove that all additional data are useless. The remaining problem is transfer of diagnostically useful separation to difficult BCN lesions while protecting the melanoma score tail. The study does not distinguish limited training budget, unresolved source/patient structure or residual morphology/label ambiguity as a unique cause.

The finite study is complete. No test/HIBA/protected external outcomes tuned the model or threshold. No unreported fraction, architecture, ensemble, preprocessing, loss or seed search followed failure.

Independent final verification (`artifacts/milk_diversity_20261107/final_verification.json`). Software checks and attempt history (`artifacts/milk_diversity_20261107/software_verification.json`).
