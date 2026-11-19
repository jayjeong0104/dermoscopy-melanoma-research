# Why the November dermoscopy experiments stopped

The November 8 contrast experiment detected all 145 melanomas on the scored development cohort. It also flagged 894 of the 1,987 non-melanomas, compared with 815 for its matched control. Across these November pilots, no candidate earned promotion under the predeclared sensitivity and false-alarm criteria. The longer-trained natural-sampling model remains the development reference. The October review explains the separate history of the archived v0.1 model and its exposure to later evaluation images. [October pipeline review](../PIPELINE_REVIEW_20261007.md)

## What held specificity back

The short-budget control had difficulty separating melanoma from other lesions in BCN even among cases it saw during training. At its logged inner threshold it correctly cleared **376 of 1,376** directly drawn BCN non-melanomas (27.33%) while detecting 243 of 252 melanomas (96.43%). On the separate BCN inner selection cohort it cleared 113 of 366 non-melanomas (30.87%) and detected 61 of 63 melanomas (96.83%). Across sources, lesion ROC-AUC was 0.8951 on the fitting pool and 0.8916 on inner selection. After giving each source and class equal weight, selection minus directly drawn fitting binary cross-entropy was −0.0036 (group-bootstrap 95% interval −0.0717 to +0.0865). These comparisons provide little evidence of a widespread fitting-to-selection gap. They apply specifically to the short control. Capacity, optimization, lesion appearance, acquisition differences and label uncertainty remain possible contributors.

A separate fitting-only audit used out-of-fold predictions. Of 1,086 historical BCN false positives, 496 were nevi, 294 basal cell carcinomas and 138 benign keratoses. A false positive here means a recorded non-melanoma called melanoma. Of these 1,086 lesions, 840 fell outside the heavy-border category, and in 880 every available view was called positive. Heavy black framing was associated with a higher false-positive rate, yet most false positives occurred in the other images. Source differences persisted after standardizing the mix of shared diagnoses. The diagnosis-standardized false-positive rates were 78.20% for BCN, 25.77% for DERM and 30.17% for HAM. These descriptive associations cannot distinguish acquisition effects from difficulty within a diagnosis.

## What contrast augmentation changed

The preprocessing audit verified the existing normalization against the pretrained backbone. In the pinned Keras environment the original scalar contrast setting only increased contrast and declared a 0–255 range for 0–1 inputs. Correcting the range alone altered 12 of 144 final augmented views, with mean absolute pixel change of 0.0000223 on the 0–1 scale. The experiment trained two candidates with symmetric contrast (±18% or ±10%) and the corrected range, matching initialization, architecture, sampling, losses and budget. The ±10% setting won inner selection at 66.90% specificity versus 65.55% for ±18% and 64.98% for control. Only the winner advanced to separate threshold calibration and scoring.

| Scored development measure | Matched control | Selected ±10% contrast | Natural reference |
| --- | ---: | ---: | ---: |
| Melanoma sensitivity | 100.00% | 100.00% | 99.31% |
| Specificity | 58.98% | 55.01% | 61.95% |
| Precision | 15.10% | 13.96% | 16.00% |
| Accuracy | 61.77% | 58.07% | 64.49% |
| Balanced accuracy | 79.49% | 77.50% | 80.63% |
| PR-AUC (average precision) | 0.4319 | 0.4095 | 0.5675 |
| ROC-AUC | 0.9117 | 0.8988 | 0.9348 |
| TN / FP / FN / TP | 1172 / 815 / 0 / 145 | 1093 / 894 / 0 / 145 | 1231 / 756 / 1 / 144 |

The paired counts below use the saved decisions for the same scored lesions at each model's frozen threshold. “New” means the control correctly cleared the lesion and the candidate flagged it. “Corrected” means the candidate cleared a control false positive.

| Source | Non-melanomas | Control false alarms | New | Corrected | Candidate false alarms | Specificity, control → candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BCN20000 | 306 | 257 | 27 | 0 | 284 | 16.01% → 7.19% |
| DERM12345 | 995 | 293 | 56 | 10 | 339 | 70.55% → 65.93% |
| HAM10000 | 686 | 265 | 13 | 7 | 271 | 61.37% → 60.50% |
| **Overall** | **1,987** | **815** | **96** | **17** | **894** | **58.98% → 55.01%** |

The candidate carried forward all 257 existing BCN false alarms. DERM accounted for the largest numerical increase (+46), while BCN had the largest specificity loss (−8.82 percentage points). ROC-AUC and average precision also declined within each source, so the degradation extended to score ranking. The experiment cannot isolate the contribution of contrast strength from the accompanying range correction. A paired group bootstrap that repeated threshold calibration gave a 95% interval of −10.23 to +5.72 percentage points for the overall specificity change. This was a single seeded comparison.

## November experiment ledger

Scored counts use 145 melanomas and 1,987 non-melanomas. Each scored pilot's matched control had 815 false positives and zero misses. The natural reference had 756 false positives and one miss. A strictly better inner result was required in studies with an inner stopping rule. A dash denotes a stage that was never scored.

| Date | Controlled change | Scored false positives | Missed melanomas | Decision |
| --- | --- | ---: | ---: | --- |
| Nov 4 | Replace 25% of each class's training exposure with SIIM | 1,037 | 0 | More false alarms |
| Nov 4 | Increase exposure to hard non-melanoma lookalikes | 801 | 2 | Two additional misses for 14 fewer false alarms |
| Nov 6 | Allocate training exposure by recorded lesion counts across sources | 742 | 2 | 8.96% fewer false alarms than control, below the 20% target, with two additional misses |
| Nov 6 | Match the source mix across the two classes | 814 | 1 | One fewer false alarm and one additional miss |
| Nov 6 | Extend fine-tuning from four to twelve epochs | — | — | Same selected epoch and same inner specificity as control |
| Nov 6 | Emphasize hard melanoma groups | 858 | 0 | More false alarms |
| Nov 6 | Conservatively trim dark borders | — | — | Inner specificity fell from 64.98% to 64.07% |
| Nov 6 | Remove the auxiliary diagnosis loss | — | — | Proposed only. The two-fold fitting-only gradient check failed the condition for training |
| Nov 6 | Double the auxiliary diagnosis-loss weight | — | — | Inner specificity fell from 64.98% to 64.68% |
| Nov 7 | Substitute screened MILK10k images for 25% of draws within class and diagnosis | 825 | 2 | More false alarms and two additional misses |
| Nov 8 | Symmetric contrast, ±18% | — | — | Runner-up on inner selection |
| Nov 8 | Symmetric contrast, ±10% | 894 | 0 | More false alarms in all three sources |

The MILK10k review compared 5,240 dermoscopy images with available local fingerprints. It found zero exact byte matches and quarantined 356 cases for perceptual similarity to existing cases or to another MILK image. The final pilot used only eligible, quality-reviewed cases. Missing patient identifiers limit overlap claims. Both the SIIM and MILK results describe a particular substitution at fixed budget.

## Evaluation limits

Each contrast model used one global threshold fixed on 2,045 separate calibration lesions at an empirical sensitivity target of 97.5%. Acceptance required at least 95% sensitivity on the scored cohort, no extra total melanoma misses, 20% fewer false positives versus both comparators, higher overall and balanced accuracy, and source-specific regression limits. The contrast study additionally required improved BCN specificity. Only a passing pilot qualified for two more seeds. Protected test and external cohorts played no role in these comparisons.

An inner-validation reproducibility discrepancy is material at a 95% target. For the control and ±10% models, the training log recorded 165/173 melanomas detected (95.38%). Replaying the saved checkpoints at those same logged thresholds gave 164/173 (94.80%). The ±18% run retained 165/173. The cause of the difference remains unresolved. Both the originally selected winner and the scored results above use their respective frozen protocols. Repeated inspection of development cohorts and incomplete patient identities limit generalization. Independent clinical sensitivity and specificity still require a separate evaluation.
