**Fitting diagnostics and bounded contrast study — November 8, 2026**

The fixed study did not meet the predefined improvement criteria.

These are development results from repeatedly inspected cohorts. No released checkpoint is replaced, no independent clinical confirmation is claimed, and the runner-up cannot be substituted after the winner fails.

Completed 2026-11-08T13:14:11-05:00. Frozen plan (`artifacts/contrast_correction_20261108/experiment_plan.json`); Decision (`artifacts/contrast_correction_20261108/study_result.json`).

**Same-inference fitting diagnosis**

This diagnostic concerns the clean matched short-budget control checkpoint 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f. It does not diagnose the best natural-sampling reference or archived v0.1. The natural reference trained on rows now used for inner selection and cannot provide a held-out fitting-gap comparison here.

Original fitting and inner-selection images use the same unaugmented one-view 300px recipe, unknown metadata, saved mixed-float16 checkpoint, and recorded-lesion mean clipped-logit aggregation. The logged selected-epoch threshold is fixed at 0.1932803392410278; it was not refitted for this diagnostic.

Training epoch metrics use augmented/dropout-active, oversampled image streams and changing weights. They are not directly comparable with these fixed-checkpoint natural-prevalence metrics. A large fitting gap is compatible with memorization or case-mix shift; it does not identify a unique cause.

Diagnostic unit: image.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_fit | 94.28% | 53.50% | 23.40% | 58.84% | 73.89% | 0.5682 | 0.8723 | [[7203, 6260], [116, 1912]] |
| drawn_group_fit | 94.28% | 53.90% | 24.46% | 59.42% | 74.09% | 0.5791 | 0.8734 | [[6904, 5904], [116, 1912]] |
| never_drawn_group_fit | undefined | 45.65% | 0.00% | 45.65% | undefined | undefined | undefined | [[299, 356], [0, 0]] |
| selection | 90.91% | 54.37% | 24.56% | 59.50% | 72.64% | 0.5313 | 0.8391 | [[1793, 1505], [49, 490]] |
| directly_drawn_unit_fit | 93.98% | 51.39% | 29.80% | 59.06% | 72.69% | 0.6068 | 0.8583 | [[3654, 3456], [94, 1467]] |
| never_drawn_unit_fit | 95.29% | 55.86% | 13.70% | 58.56% | 75.58% | 0.5545 | 0.9054 | [[3549, 2804], [22, 445]] |

| Cohort | Rows | Melanoma prevalence | BCE | Class-balanced BCE | Brier |
| --- | --- | --- | --- | --- | --- |
| all_fit | 15491 | 13.09% | 0.3446 | 0.4766 | 0.1066 |
| drawn_group_fit | 14836 | 13.67% | 0.3450 | 0.4757 | 0.1069 |
| never_drawn_group_fit | 655 | 0.00% | 0.3335 | undefined | 0.1016 |
| selection | 3837 | 14.05% | 0.3664 | 0.5249 | 0.1167 |
| directly_drawn_unit_fit | 8671 | 18.00% | 0.3713 | 0.4965 | 0.1186 |
| never_drawn_unit_fit | 6820 | 6.85% | 0.3106 | 0.4136 | 0.0914 |

Diagnostic unit: recorded_lesion.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_fit | 93.15% | 64.71% | 16.51% | 66.69% | 78.93% | 0.4523 | 0.8951 | [[6055, 3302], [48, 653]] |
| drawn_group_fit | 93.15% | 65.32% | 17.45% | 67.35% | 79.24% | 0.4644 | 0.8970 | [[5821, 3090], [48, 653]] |
| never_drawn_group_fit | undefined | 52.47% | 0.00% | 52.47% | undefined | undefined | undefined | [[234, 212], [0, 0]] |
| selection | 94.80% | 64.98% | 16.94% | 67.07% | 79.89% | 0.4727 | 0.8916 | [[1492, 804], [9, 164]] |
| directly_drawn_unit_fit | 94.06% | 57.40% | 21.01% | 61.34% | 75.73% | 0.5209 | 0.8784 | [[3130, 2323], [39, 618]] |
| never_drawn_unit_fit | 79.55% | 74.92% | 3.45% | 74.97% | 77.23% | 0.0946 | 0.8594 | [[2925, 979], [9, 35]] |

| Cohort | Rows | Melanoma prevalence | BCE | Class-balanced BCE | Brier |
| --- | --- | --- | --- | --- | --- |
| all_fit | 10058 | 6.97% | 0.2600 | 0.4792 | 0.0756 |
| drawn_group_fit | 9612 | 7.29% | 0.2591 | 0.4778 | 0.0753 |
| never_drawn_group_fit | 446 | 0.00% | 0.2798 | undefined | 0.0831 |
| selection | 2469 | 7.01% | 0.2642 | 0.4785 | 0.0783 |
| directly_drawn_unit_fit | 6110 | 10.75% | 0.3048 | 0.4844 | 0.0943 |
| never_drawn_unit_fit | 3948 | 1.11% | 0.1907 | 0.6123 | 0.0468 |

Fitting diagnostic source: BCN20000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_fit | 96.43% | 27.50% | 18.65% | 37.63% | 61.96% | 0.5163 | 0.8222 | [[402, 1060], [9, 243]] |
| drawn_group_fit | 96.43% | 27.33% | 19.55% | 38.02% | 61.88% | 0.5270 | 0.8210 | [[376, 1000], [9, 243]] |
| never_drawn_group_fit | undefined | 30.23% | 0.00% | 30.23% | undefined | undefined | undefined | [[26, 60], [0, 0]] |
| selection | 96.83% | 30.87% | 19.43% | 40.56% | 63.85% | 0.4598 | 0.7777 | [[113, 253], [2, 61]] |
| directly_drawn_unit_fit | 96.43% | 27.33% | 19.55% | 38.02% | 61.88% | 0.5270 | 0.8210 | [[376, 1000], [9, 243]] |
| never_drawn_unit_fit | undefined | 30.23% | 0.00% | 30.23% | undefined | undefined | undefined | [[26, 60], [0, 0]] |

Fitting diagnostic source: DERM12345.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_fit | 87.10% | 75.30% | 10.61% | 75.69% | 81.20% | 0.4084 | 0.9056 | [[3467, 1137], [20, 135]] |
| drawn_group_fit | 87.10% | 76.38% | 11.44% | 76.74% | 81.74% | 0.4196 | 0.9086 | [[3379, 1045], [20, 135]] |
| never_drawn_group_fit | undefined | 48.89% | 0.00% | 48.89% | undefined | undefined | undefined | [[88, 92], [0, 0]] |
| selection | 94.44% | 74.07% | 10.59% | 74.72% | 84.26% | 0.7127 | 0.9501 | [[820, 287], [2, 34]] |
| directly_drawn_unit_fit | 90.09% | 71.22% | 26.46% | 73.17% | 80.66% | 0.6492 | 0.9125 | [[688, 278], [11, 100]] |
| never_drawn_unit_fit | 79.55% | 76.39% | 3.91% | 76.43% | 77.97% | 0.1068 | 0.8655 | [[2779, 859], [9, 35]] |

Fitting diagnostic source: HAM10000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_fit | 93.54% | 66.42% | 19.93% | 68.65% | 79.98% | 0.4536 | 0.8884 | [[2186, 1105], [19, 275]] |
| drawn_group_fit | 93.54% | 66.41% | 20.83% | 68.75% | 79.97% | 0.4653 | 0.8889 | [[2066, 1045], [19, 275]] |
| never_drawn_group_fit | undefined | 66.67% | 0.00% | 66.67% | undefined | undefined | undefined | [[120, 60], [0, 0]] |
| selection | 93.24% | 67.92% | 20.72% | 70.01% | 80.58% | 0.3917 | 0.8698 | [[559, 264], [5, 69]] |
| directly_drawn_unit_fit | 93.54% | 66.41% | 20.83% | 68.75% | 79.97% | 0.4653 | 0.8889 | [[2066, 1045], [19, 275]] |
| never_drawn_unit_fit | undefined | 66.67% | 0.00% | 66.67% | undefined | undefined | undefined | [[120, 60], [0, 0]] |

Equal source/class mass controls only those observed margins. AP remains prevalence dependent. Descriptive bootstrap resamples known groups independently within each role and source, holds checkpoint/threshold fixed, and excludes training variation, adaptive selection and unidentified patient clustering.

| Cohort | Source/class-balanced BCE | Source/class-balanced Brier | Macro sensitivity | Macro specificity |
| --- | --- | --- | --- | --- |
| all_fit | 0.5001 | 0.1680 | 92.35% | 56.41% |
| drawn_group_fit | 0.4995 | 0.1677 | 92.35% | 56.70% |
| selection | 0.4824 | 0.1611 | 94.84% | 57.62% |
| directly_drawn_unit_fit | 0.4860 | 0.1620 | 93.35% | 54.99% |

| Comparison: selection minus fitting subset | Metric | Point difference | Descriptive 95% interval | Valid replicates |
| --- | --- | --- | --- | --- |
| all_fit | source_class_balanced_BCE | -0.0177 | -0.0855 to +0.0728 | 1000 |
| all_fit | source_class_balanced_Brier | -0.0069 | -0.0329 to +0.0282 | 1000 |
| all_fit | macro_sensitivity | +2.4834 pp | -3.5572 to +7.5075 pp | 1000 |
| all_fit | macro_specificity | +1.2155 pp | -1.8426 to +4.1843 pp | 1000 |
| drawn_group_fit | source_class_balanced_BCE | -0.0172 | -0.0889 to +0.0752 | 1000 |
| drawn_group_fit | source_class_balanced_Brier | -0.0066 | -0.0346 to +0.0302 | 1000 |
| drawn_group_fit | macro_sensitivity | +2.4834 pp | -3.6485 to +7.9746 pp | 1000 |
| drawn_group_fit | macro_specificity | +0.9189 pp | -2.1362 to +3.7066 pp | 1000 |
| never_drawn_group_fit | insufficient source/class support | undefined | undefined | 0 |
| directly_drawn_unit_fit | source_class_balanced_BCE | -0.0036 | -0.0717 to +0.0865 | 1000 |
| directly_drawn_unit_fit | source_class_balanced_Brier | -0.0009 | -0.0266 to +0.0328 | 1000 |
| directly_drawn_unit_fit | macro_sensitivity | +1.4857 pp | -4.3180 to +6.5046 pp | 1000 |
| directly_drawn_unit_fit | macro_specificity | +2.6380 pp | -0.3210 to +5.5700 pp | 1000 |

The checkpoint and logged threshold were selected using this inner-selection cohort: optimistic development diagnostics, not fresh validation or confirmation.

No inference augmentation/dropout; training epoch metrics are not directly comparable to these deterministic metrics.

All-fit includes units never drawn before the selected checkpoint. Drawn groups may contain undrawn images/lesions; schedule exposure does not certify every optimizer update used that image.

Patient IDs are missing in some sources; recorded lesion/known-patient grouping does not certify patient independence.

AP and unbalanced BCE/Brier depend on prevalence/case mix; source/class standardization controls those margins only, not latent morphology/acquisition/label quality.

Descriptive bootstrap intervals hold checkpoint/threshold fixed and omit training variation, adaptive selection, and unidentified patient clustering.

A large gap is compatible with memorization or domain/case-mix shift; poor fit is compatible with underoptimization, regularization, labels or capacity. Neither establishes a unique cause.

**Normalization and augmentation audit**

Normalization already matches the saved EfficientNetV2-B1 ImageNet affine: decode/resize÷255, scale255, B1÷255, then ImageNet mean/std. Maximum numerical error was 0.0013 from mixed-float16 rounding; an extra÷255 negative control produced error 4.4461. No additional normalization is introduced.

Pinned Keras scalar RandomContrast(0.18) serializes as[0,.18] and samples only 1.0–1.18×, despite its docstring promising a symmetric scalar range. It also declares 0–255 while receiving 0–1. Saturation(.4,.6) means approximately0.667–1.5×; hue.04 means ±0.02 hue cycles; erasing factor.15 has mean application probability 7.5%, with clipped normal noise fill.

The fixed 48-image, 144-view fitting-only audit matched all 48 full-Sequential replays exactly. Correcting only contrast clipping range changed 12/144 final views, with mean absolute pixel change 0.00002234. This is a small measured input effect, not proof that the range mismatch explains the predictive deficit.

All eight fixed first-view contact sheets were inspected. Reflection can create repeated frame/hair context or polygonal border lines; erasing and strong color shifts are visible in some examples. These observations neither certify diagnostic context nor prove a cause of false positives. No geometric, saturation, erasing or noise change is bundled into this study.

Numerical augmentation evidence (`artifacts/fit_regime_20261108/augmentation/audit_results.json`); Bound visual observations (`artifacts/fit_regime_20261108/augmentation/visual_review.json`).

**Fixed experiment and stopping rules**

The short-budget clean control does not show a broad fitting-to-inner-selection gap: recorded-lesion ROC-AUC is 0.89509 on all fitting lesions and 0.89161 on selection. Source/class-balanced BCE on directly drawn lesions is 0.48599 versus 0.48238 on selection; the selection-minus-fit difference is -0.00361 with a descriptive 95% interval [-0.07168, 0.08648]. BCN separation is weak even among exposed fitting lesions (27.33% specificity at 96.43% sensitivity, ROC-AUC 0.82099), while selection ROC-AUC is 0.77773. This is compatible with insufficient learned discrimination and a source-specific generalization component; it does not prove inadequate capacity, a wrong learning rate, or broad memorization. More epochs already failed the prior bounded budget-extension study.

The isolated hypothesis is that restoring symmetric training contrast, with either the original nominal strength 0.18 or a conservative strength 0.10, improves useful lesion contrast coverage and learned discrimination. Both candidates explicitly use the actual 0-to-1 pixel range. Only two fields of one augmentation layer change; symmetry and clipping contributions cannot be separately identified. Normalization already matches the pretrained backbone, and the range-only audit showed a small effect, so neither additional normalization nor a large predictive gain is presumed. Architecture, learning-rate policy, dropout, data, exact draws, loss and budget remain fixed. This tests a demonstrable implementation discrepancy before considering an architecture or optimizer change.

The diagnostic uses the original logged threshold without refitting. Its actual selection replay catches 164/173 melanomas (94.7977%; nine misses), whereas the historical callback logged 165/173. A positive replay score is about 0.00003083 below the cutoff. The precise cause of this small replay discrepancy has not been isolated; it is not rounded up or repaired using diagnostic labels. Candidate selection continues to use the fixed callback rule, and any outer claim must separately pass actual frozen-calibration scoring sensitivity and all original source/false-positive gates.

Exactly two pilot strengths are attempted: symmetric contrast(.18,.18) and(.10,.10), both with range(0,1). Only the existing contrast layer fields change. Architecture, resize, losses, optimizer/LR policy, dropout, fine-tuning scope, sampling draws, metadata and two-head/four-fine budget remain matched. Full variable/RNG initialization must equal its verified matched control before any optimizer update.

Seed 42 reuses the verified clean control. The inner winner is frozen using specificity at 95% melanoma sensitivity and the declared tie rule; both strengths are reported. The winner must strictly beat control inner specificity before separate calibration/scoring. The two-candidate comparison adds model-selection opportunity and is not independent confirmation.

Separate calibration groups set 97.5% empirical melanoma sensitivity before scoring. Acceptance requires ≥95% scored sensitivity, no extra total melanoma misses, ≥20% fewer false positives versus both matched control and natural reference, higher accuracy and balanced accuracy, source sensitivity/specificity losses ≤3 percentage points, ≤1 extra source miss, and strictly better BCN specificity. A passing pilot triggers exactly matched seeds 137 and 314 using the frozen strength. No runner-up fallback or threshold search follows failure.

The natural reference is an additional absolute comparator with a different longer training budget. It is not the matched experimental control. Known patients/lesions remain grouped; missing identifiers prevent complete patient-independence certification.

Completed seeds: [42]. Unattempted seeds: [137, 314]. Frozen winner: candidate_010. Decision reason: Frozen pilot winner failed an inner or outer gate; no runner-up substitution or repeats.

**Seed 42: every attempted arm**

| Arm | New training | Selected stage/epoch | Checkpoint SHA256 | Image draws | Training seconds/attempts |
| --- | --- | --- | --- | --- | --- |
| Matched control | False | finetune/3 | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f | 24000 | 1685.6/1 |
| Symmetric contrast 0.18 | True | finetune/1 | 8591fdcf224835be969e6b911c977529b7566190c20f5f70e845af16bb8c64b6 | 24000 | 2076.0/1 |
| Symmetric contrast 0.10 | True | finetune/1 | 9acad520a1530f65e90820c8ba8604cefd770a3d5d9722fb3ef190d4d28d8e5f | 24000 | 1808.2/1 |

Selected-epoch inner aggregate metrics (selection-biased):

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 95.38% | 64.98% | 17.03% | 67.11% | 80.18% | 0.4726 | 0.8916 | [[1492, 804], [8, 165]] |
| Symmetric contrast 0.18 | 95.38% | 65.55% | 17.26% | 67.64% | 80.46% | 0.4560 | 0.8873 | [[1505, 791], [8, 165]] |
| Symmetric contrast 0.10 | 95.38% | 66.90% | 17.84% | 68.89% | 81.14% | 0.4544 | 0.8877 | [[1536, 760], [8, 165]] |

| Arm | Stage | Epoch | Training binary loss | Inner PR-AUC(AP) | Inner ROC-AUC | Inner specificity@95% |
| --- | --- | --- | --- | --- | --- | --- |
| Matched control | head | 1 | 0.4843 | 0.4005 | 0.8695 | 58.10% |
| Matched control | head | 2 | 0.4459 | 0.4448 | 0.8843 | 61.93% |
| Matched control | finetune | 1 | 0.4275 | 0.4611 | 0.8862 | 63.41% |
| Matched control | finetune | 2 | 0.4035 | 0.4562 | 0.8885 | 64.42% |
| Matched control | finetune | 3 | 0.4128 | 0.4726 | 0.8916 | 64.98% |
| Matched control | finetune | 4 | 0.3952 | 0.4762 | 0.8868 | 61.15% |
| Symmetric contrast 0.18 | head | 1 | 0.4867 | 0.4133 | 0.8739 | 59.41% |
| Symmetric contrast 0.18 | head | 2 | 0.4482 | 0.4441 | 0.8848 | 63.55% |
| Symmetric contrast 0.18 | finetune | 1 | 0.4320 | 0.4560 | 0.8873 | 65.55% |
| Symmetric contrast 0.18 | finetune | 2 | 0.4061 | 0.4449 | 0.8877 | 62.94% |
| Symmetric contrast 0.18 | finetune | 3 | 0.4168 | 0.4661 | 0.8912 | 63.28% |
| Symmetric contrast 0.18 | finetune | 4 | 0.3975 | 0.4696 | 0.8901 | 62.89% |
| Symmetric contrast 0.10 | head | 1 | 0.4847 | 0.4119 | 0.8738 | 59.71% |
| Symmetric contrast 0.10 | head | 2 | 0.4464 | 0.4389 | 0.8848 | 64.02% |
| Symmetric contrast 0.10 | finetune | 1 | 0.4293 | 0.4544 | 0.8877 | 66.90% |
| Symmetric contrast 0.10 | finetune | 2 | 0.4046 | 0.4433 | 0.8878 | 62.06% |
| Symmetric contrast 0.10 | finetune | 3 | 0.4157 | 0.4644 | 0.8914 | 62.54% |
| Symmetric contrast 0.10 | finetune | 4 | 0.3952 | 0.4695 | 0.8903 | 61.80% |

After the immutable study decision, every attempted selected model receives descriptive inner-source reporting at its own logged threshold. Seed 42 control reuses the verified fit diagnostic cache. These metrics cannot revise the winner or decision; thresholds were not refitted.

Fixed logged thresholds: {'control': 0.1932803392410278, 'candidate_018': 0.2170508205890655, 'candidate_010': 0.2252360433340072}. Paired descriptive intervals conditional on selected models and logged inner thresholds; no checkpoint/operating-point selection or training variation.

Postdecision inner slice: ALL.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 94.80% | 64.98% | 16.94% | 67.07% | 79.89% | 0.4727 | 0.8916 | [[1492, 804], [9, 164]] |
| Symmetric contrast 0.18 | 95.38% | 65.59% | 17.28% | 67.68% | 80.48% | 0.4560 | 0.8873 | [[1506, 790], [8, 165]] |
| Symmetric contrast 0.10 | 94.80% | 66.94% | 17.77% | 68.89% | 80.87% | 0.4543 | 0.8876 | [[1537, 759], [9, 164]] |

| Candidate minus control / relative FP reduction | Metric | Descriptive 95% interval |
| --- | --- | --- |
| Symmetric contrast 0.18 | sensitivity | -1.96 to +3.30 pp |
| Symmetric contrast 0.18 | specificity | -0.52 to +1.78 pp |
| Symmetric contrast 0.18 | precision | -0.26 to +0.94 pp |
| Symmetric contrast 0.18 | accuracy | -0.48 to +1.72 pp |
| Symmetric contrast 0.18 | balanced_accuracy | -0.80 to +2.00 pp |
| Symmetric contrast 0.18 | false_positive_reduction_fraction | -1.50 to +5.11 % |
| Symmetric contrast 0.10 | sensitivity | -2.42 to +2.35 pp |
| Symmetric contrast 0.10 | specificity | +0.83 to +3.14 pp |
| Symmetric contrast 0.10 | precision | +0.23 to +1.44 pp |
| Symmetric contrast 0.10 | accuracy | +0.77 to +2.93 pp |
| Symmetric contrast 0.10 | balanced_accuracy | -0.32 to +2.26 pp |
| Symmetric contrast 0.10 | false_positive_reduction_fraction | +2.41 to +8.92 % |

Postdecision inner slice: BCN20000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 96.83% | 30.87% | 19.43% | 40.56% | 63.85% | 0.4598 | 0.7777 | [[113, 253], [2, 61]] |
| Symmetric contrast 0.18 | 98.41% | 26.23% | 18.67% | 36.83% | 62.32% | 0.4580 | 0.7626 | [[96, 270], [1, 62]] |
| Symmetric contrast 0.10 | 98.41% | 27.05% | 18.84% | 37.53% | 62.73% | 0.4568 | 0.7629 | [[99, 267], [1, 62]] |

| Candidate minus control / relative FP reduction | Metric | Descriptive 95% interval |
| --- | --- | --- |
| Symmetric contrast 0.18 | sensitivity | +0.00 to +5.36 pp |
| Symmetric contrast 0.18 | specificity | -7.63 to -1.95 pp |
| Symmetric contrast 0.18 | precision | -1.57 to +0.06 pp |
| Symmetric contrast 0.18 | accuracy | -6.29 to -1.40 pp |
| Symmetric contrast 0.18 | balanced_accuracy | -3.43 to +0.74 pp |
| Symmetric contrast 0.18 | false_positive_reduction_fraction | -11.44 to -2.84 % |
| Symmetric contrast 0.10 | sensitivity | +0.00 to +5.36 pp |
| Symmetric contrast 0.10 | specificity | -6.74 to -1.32 pp |
| Symmetric contrast 0.10 | precision | -1.38 to +0.24 pp |
| Symmetric contrast 0.10 | accuracy | -5.59 to -0.70 pp |
| Symmetric contrast 0.10 | balanced_accuracy | -3.02 to +1.20 pp |
| Symmetric contrast 0.10 | false_positive_reduction_fraction | -10.08 to -1.82 % |

Postdecision inner slice: DERM12345.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 94.44% | 74.07% | 10.59% | 74.72% | 84.26% | 0.7127 | 0.9501 | [[820, 287], [2, 34]] |
| Symmetric contrast 0.18 | 97.22% | 75.52% | 11.44% | 76.20% | 86.37% | 0.6723 | 0.9476 | [[836, 271], [1, 35]] |
| Symmetric contrast 0.10 | 94.44% | 77.33% | 11.93% | 77.87% | 85.89% | 0.6709 | 0.9485 | [[856, 251], [2, 34]] |

| Candidate minus control / relative FP reduction | Metric | Descriptive 95% interval |
| --- | --- | --- |
| Symmetric contrast 0.18 | sensitivity | +0.00 to +12.50 pp |
| Symmetric contrast 0.18 | specificity | -0.41 to +3.48 pp |
| Symmetric contrast 0.18 | precision | -0.01 to +2.06 pp |
| Symmetric contrast 0.18 | accuracy | -0.34 to +3.44 pp |
| Symmetric contrast 0.18 | balanced_accuracy | +0.00 to +6.95 pp |
| Symmetric contrast 0.18 | false_positive_reduction_fraction | -1.62 to +13.19 % |
| Symmetric contrast 0.10 | sensitivity | +0.00 to +0.00 pp |
| Symmetric contrast 0.10 | specificity | +1.40 to +5.31 pp |
| Symmetric contrast 0.10 | precision | +0.33 to +2.82 pp |
| Symmetric contrast 0.10 | accuracy | +1.36 to +5.18 pp |
| Symmetric contrast 0.10 | balanced_accuracy | +0.70 to +2.66 pp |
| Symmetric contrast 0.10 | false_positive_reduction_fraction | +5.25 to +20.60 % |

Postdecision inner slice: HAM10000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 93.24% | 67.92% | 20.72% | 70.01% | 80.58% | 0.3917 | 0.8698 | [[559, 264], [5, 69]] |
| Symmetric contrast 0.18 | 91.89% | 69.74% | 21.45% | 71.57% | 80.82% | 0.3800 | 0.8724 | [[574, 249], [6, 68]] |
| Symmetric contrast 0.10 | 91.89% | 70.72% | 22.01% | 72.46% | 81.30% | 0.3785 | 0.8725 | [[582, 241], [6, 68]] |

| Candidate minus control / relative FP reduction | Metric | Descriptive 95% interval |
| --- | --- | --- |
| Symmetric contrast 0.18 | sensitivity | -6.02 to +2.99 pp |
| Symmetric contrast 0.18 | specificity | +0.61 to +3.06 pp |
| Symmetric contrast 0.18 | precision | -0.31 to +1.78 pp |
| Symmetric contrast 0.18 | accuracy | +0.45 to +2.68 pp |
| Symmetric contrast 0.18 | balanced_accuracy | -2.19 to +2.60 pp |
| Symmetric contrast 0.18 | false_positive_reduction_fraction | +2.02 to +9.36 % |
| Symmetric contrast 0.10 | sensitivity | -6.02 to +2.99 pp |
| Symmetric contrast 0.10 | specificity | +1.47 to +4.19 pp |
| Symmetric contrast 0.10 | precision | +0.19 to +2.41 pp |
| Symmetric contrast 0.10 | accuracy | +1.23 to +3.79 pp |
| Symmetric contrast 0.10 | balanced_accuracy | -1.68 to +3.06 pp |
| Symmetric contrast 0.10 | false_positive_reduction_fraction | +4.73 to +12.86 % |

Scored development results at frozen calibration thresholds: {'control': 0.1426575, 'candidate': 0.12556371, 'natural_reference': 0.014498811}.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| Frozen winning contrast | 100.00% | 55.01% | 13.96% | 58.07% | 77.50% | 0.4095 | 0.8988 | [[1093, 894], [0, 145]] |
| Natural reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

Scored source: BCN20000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| Frozen winning contrast | 100.00% | 7.19% | 15.48% | 20.67% | 53.59% | 0.4287 | 0.7954 | [[22, 284], [0, 52]] |
| Natural reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |

Scored source: DERM12345.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| Frozen winning contrast | 100.00% | 65.93% | 8.63% | 66.99% | 82.96% | 0.5032 | 0.9398 | [[656, 339], [0, 32]] |
| Natural reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |

Scored source: HAM10000.

| Arm/cohort | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC | [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| Frozen winning contrast | 100.00% | 60.50% | 18.37% | 63.72% | 80.25% | 0.3606 | 0.8808 | [[415, 271], [0, 61]] |
| Natural reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

| Comparator | False-positive reduction | Passed | Failed gates |
| --- | --- | --- | --- |
| Matched control | -9.69% | False | false_positives_reduced_at_least_20_percent, overall_accuracy_strictly_higher, balanced_accuracy_strictly_higher, all_source_regression_limits_pass |
| Natural reference | -18.25% | False | false_positives_reduced_at_least_20_percent, overall_accuracy_strictly_higher, balanced_accuracy_strictly_higher, all_source_regression_limits_pass |

Paired group bootstrap; calibration and scoring groups resampled separately; thresholds refitted at 97.5% within every replicate.

| Comparator | Metric | Conditional 95% interval |
| --- | --- | --- |
| Matched control | sensitivity_change | -2.81 to +4.23 pp |
| Matched control | specificity_change | -10.23 to +5.72 pp |
| Matched control | accuracy_change | -9.51 to +5.24 pp |
| Matched control | balanced_accuracy_change | -4.93 to +2.22 pp |
| Matched control | false_positive_reduction_fraction | -26.02 to +13.70 % |
| Natural reference | sensitivity_change | -2.04 to +11.54 pp |
| Natural reference | specificity_change | -25.73 to +6.63 pp |
| Natural reference | accuracy_change | -23.53 to +6.17 pp |
| Natural reference | balanced_accuracy_change | -11.53 to +3.01 pp |
| Natural reference | false_positive_reduction_fraction | -120.76 to +15.41 % |

The finite study is complete. These results support only the recorded development conclusion; they do not prove a technological ceiling or a unique explanation of the remaining BCN errors. No test/HIBA/protected external outcomes guided this study, and no released model was replaced.

Independent verification (`artifacts/contrast_correction_20261108/verification.json`); Software checks (`artifacts/contrast_correction_20261108/software_verification.json`).
