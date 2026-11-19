# BCN false-positive audit and controlled border experiment

Reviewed report: reporting-only corrections clarify units and unexecuted evaluation, and add independently reconstructed descriptive inner metrics. The frozen source report and all study rules, artifacts and decisions remain unchanged.

The bounded border candidate was rejected under the predefined acceptance rules.

The objective is higher specificity while preserving at least 95% melanoma sensitivity. These are reused development results; no independent clinical confirmation or released-model replacement is established.

Completed 2026-11-06T18:20:31-05:00. Frozen plan (`artifacts/bcn_border_20261106/experiment_plan.json`); Decision (`artifacts/bcn_border_20261106/study_result.json`).

## Training-only cause investigation

Only original fitting images, their held-out-group OOF predictions, and saved geometry descriptors informed this intervention. Black framing is associated with false-positive scores within BCN diagnosis/fold strata and within repeated views of the same recorded lesion. These associations cannot identify a single cause: view, magnification, device and capture conditions remain confounded. Labels were not changed or clinically readjudicated.

| OOF fold | Diagnosis-standardized FPR change, high minus low border (percentage points) | Supported non-melanoma IDs |
| --- | --- | --- |
| 0 | +27.46 pp | 731 |
| 1 | +15.69 pp | 731 |

| Target | OOF fold | Same-lesion pairs | Mean logit change | Median logit change | Fraction increasing |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 217 | 0.8740 | 0.7999 | 83.41% |
| 0 | 1 | 185 | 0.2495 | 0.3098 | 59.46% |
| 1 | 0 | 51 | -0.0377 | -0.1130 | 37.25% |
| 1 | 1 | 56 | -0.2055 | -0.2170 | 35.71% |

The historical association descriptor uses a Pillow RGB thumbnail (long edge 96), dark threshold 20, and the outer 10% band; high border means at least 50% dark border pixels. The intervention and preservation audit instead use original full-resolution TensorFlow-decoded pixels. These are distinct measurements.

The paired comparisons are exploratory and not multiplicity-adjusted; a source association is not causal proof of shortcut learning. In the original fitting-only OOF audit, the high-border group had 246 false positives among 270 non-melanoma recorded lesions; the other group had 840 among 1,192. Thus 77.35% of those false positives occurred outside the high-border category. Framing does not account for the full error pattern, and this category is distinct from the new trimming rule.

## One fixed preprocessing change

The candidate applies symmetric_dark_trim_v1 to decoded uint8 RGB, independently of source, diagnosis and labels. It finds the bounding support of any channel>20, computes the smallest proportional border margin, leaves a 2% margin, and trims symmetrically by at most 10% per side. All-dark images remain unchanged. The original square resize and later augmentation remain unchanged. The same recipe was planned for training, selection, calibration and scoring; only training and inner selection ran for this rejected candidate.

The image audit verifies zero above-threshold pixels removed. This pixel property is not clinical lesion segmentation: very dark tissue may lie below the threshold, and visual review cannot establish preservation for every clinical case.

| BCN fitting images | Recorded lesions | Changed images | Changed recorded lesions | Mean removed area | Maximum removed area |
| --- | --- | --- | --- | --- | --- |
| 5930 | 1714 | 1077 | 584 | 3.95% | 35.87% |

Feasibility records (`artifacts/bcn_border_20261106/audit/feasibility.csv`); Other-source applicability (`artifacts/bcn_border_20261106/audit/applicability.csv`); Visual review (`artifacts/bcn_border_20261106/audit/visual_review.json`).

Both arms preserve the entire original V1 draw schedule, source/class/patient/lesion exposure, architecture, loss, fresh ImageNet initialization, metadata masking, 2 head plus 4 fine-tuning epochs, 1,000 microbatches per epoch, batch 4 and accumulation 4. Only candidate preprocessing changes. Seed 42 reuses the verified historical control; it is not a newly trained contemporary comparison.

## Selection, calibration and stopping

Best inner specificity at 95% sensitivity selects the checkpoint, with earliest stage/epoch ties. Candidate specificity must strictly exceed its matched control before any new outer inference. Thresholds use only separate calibration groups at 97.5% empirical sensitivity and freeze before scoring. The protected test/HIBA/external cohorts remain unused.

Original acceptance requires ≥95% scored melanoma sensitivity, ≥20% fewer false positives versus BOTH matched control and natural reference, no extra total melanoma misses, higher accuracy and balanced accuracy, and every source within 3 percentage points of sensitivity and specificity loss with at most 1 extra source miss. This study additionally requires strictly higher BCN specificity versus its matched control.

Only a fully passing pilot authorizes both matched repeat pairs 137/314. All pairs finish training once authorized; inner-rejected pairs receive no new outer inference. Repeated acceptance requires every seed's original safety/accuracy/source guards and BCN improvement, mean FP reduction≥20% versus both references,and every paired specificity-change 95% interval lower bound>0. No fallback candidate or relaxed rule is used.

| Seed | Control inner specificity | Candidate inner specificity | Selected stage/epoch | Inner gate | Outer evaluation |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.6498 | 0.6407 | finetune/2 | fail | skipped |

Completed seeds: 42. Unattempted seeds: 137, 314.

Saved decision: Pilot failed inner selection; no new outer inference or repeat training..

## Seed 42: training-only rejection

No calibration threshold, scored confusion matrix or outer metric was estimated for this candidate.

### Descriptive aggregate inner-selection results

These results use the same 2,469 recorded lesion IDs (173 melanoma, 2,296 non-melanoma) that selected the checkpoints. Both the checkpoint and the descriptive operating threshold were chosen using these inner labels; the 95.38% sensitivity is not the result of a separately calibrated operating policy. They aggregate all sources and are not BCN-specific performance estimates.

| Inner-selection metric | Matched control | Border candidate |
| --- | ---: | ---: |
| Melanoma sensitivity | 95.38% | 95.38% |
| Specificity | 64.98% | 64.07% |
| Precision | 17.03% | 16.67% |
| Overall accuracy | 67.11% | 66.26% |
| Balanced accuracy | 80.18% | 79.72% |
| PR-AUC (AP) | 0.4726 | 0.4462 |
| ROC-AUC | 0.8916 | 0.8876 |
| False positives | 804 | 825 |
| Missed melanomas | 8 | 8 |
| Confusion matrix [[TN, FP], [FN, TP]] | [[1492, 804], [8, 165]] | [[1471, 825], [8, 165]] |

Both selected checkpoints detected 165 of 173 melanomas. The candidate produced 21 additional inner false positives (804 to 825), with specificity lower by 0.91 percentage points. No source-specific candidate operating results were estimated, because the predefined inner gate prevented outer evaluation. The candidate remains rejected.

## Uncertainty and remaining bottleneck

The 2,000-replicate calibration/scoring bootstrap was planned only for candidates passing inner selection. It was not run for this rejected candidate. No outer comparison, calibrated operating threshold, repeated-seed comparison, or confidence interval was produced. The single-seed inner results below are descriptive and selection-biased, because the same inner cohort selected the checkpoint. They are not fresh confirmation.

A failed result rejects this fixed conservative border candidate. It does not establish that black framing is irrelevant or identify whether morphology, magnification, acquisition, or label uncertainty principally limits BCN discrimination. Remaining source-specific false positives and sensitivity must guide any separately authorized investigation.

Known patient/lesion groups remain separated wherever IDs exist; missing patient IDs and DERM image proxies prevent complete independence claims. Reused development cohorts and repeat seeds are not independent patients. No eligible untouched confirmation cohort was established.

## Attempted checkpoints, budget and runtime

| Seed | Arm | Stage | Best epoch | Inner specificity@95% | Selection | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | head | 2 | 0.6193 | not selected | de1ae8b4c9f96fceca21e13073b35a4e1af2eb527511c34cd33363d4200cd4c9 |
| 42 | Matched control (cached Nov 4) | finetune | 3 | 0.6498 | selected | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| 42 | Conservative border trim | head | 2 | 0.6389 | not selected | bfa13e18d18a8173405064a8d06715b1263229451d2fd328008943f5a8133221 |
| 42 | Conservative border trim | finetune | 2 | 0.6407 | selected | 52a930f75ffaf0091dd5c9d60da0b79d1c332ebb47badadab95d6196630fb7e8 |

| Seed | Arm | Stage | Epoch | Inner specificity@95% | AP | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | head | 1 | 0.5810 | 0.4005 | 0.8695 |
| 42 | Matched control (cached Nov 4) | head | 2 | 0.6193 | 0.4448 | 0.8843 |
| 42 | Matched control (cached Nov 4) | finetune | 1 | 0.6341 | 0.4611 | 0.8862 |
| 42 | Matched control (cached Nov 4) | finetune | 2 | 0.6442 | 0.4562 | 0.8885 |
| 42 | Matched control (cached Nov 4) | finetune | 3 | 0.6498 | 0.4726 | 0.8916 |
| 42 | Matched control (cached Nov 4) | finetune | 4 | 0.6115 | 0.4762 | 0.8868 |
| 42 | Conservative border trim | head | 1 | 0.5814 | 0.4026 | 0.8704 |
| 42 | Conservative border trim | head | 2 | 0.6389 | 0.4201 | 0.8831 |
| 42 | Conservative border trim | finetune | 1 | 0.6259 | 0.4492 | 0.8863 |
| 42 | Conservative border trim | finetune | 2 | 0.6407 | 0.4462 | 0.8876 |
| 42 | Conservative border trim | finetune | 3 | 0.6254 | 0.4664 | 0.8908 |
| 42 | Conservative border trim | finetune | 4 | 0.6111 | 0.4665 | 0.8865 |

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Image draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Matched control (cached Nov 4) | finetune | 4 | 4000 | 999 | 1 | 16000 |
| 42 | Conservative border trim | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Conservative border trim | finetune | 4 | 4000 | 999 | 1 | 16000 |

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control (cached Nov 4) | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Conservative border trim | training | 1 | 2026-11-06T17:51:40-05:00 | 2026-11-06T18:20:26-05:00 | 29.82 | complete |

New training runs: 1. Recorded new-phase time: 29.82 minutes, excluding verification, orchestration and unrecorded interruptions. Attempt rows retain their saved statuses; an interrupted process may have an unfinished historical status.

## Verification and artifacts

Independent verification passed 26456 checks across 654 hashed artifacts and 8 completion markers. This renderer rechecks consumed records against saved verification hashes.

Verification (`artifacts/bcn_border_20261106/final_verification.json`); Fitting-only audit (`artifacts/bcn_border_20261106/audit/audit.json`); Report provenance (`artifacts/bcn_border_20261106/report_provenance.json`).

The clean natural reference c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f has a different historical budget/selection and is an absolute development benchmark. The archived v0.1 release 62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171 is preserved and never supplies initialization.

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| Pinned CPU fitting audit, bounded trim, exact matching, evaluation and reporting guards | 78 | True | Log (`artifacts/bcn_border_20261106/software_attempts/attempt_1.log`) |

Seed 42, Matched control (cached Nov 4): Selection (`artifacts/training_error_study_20261104/seed_42/control/selection.json`); Checkpoint (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/best_finetune_model.keras`); Resumable run (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/sampling_exposure_consumed.json`).

Seed 42, Conservative border trim: Selection (`artifacts/bcn_border_20261106/seed_42/candidate/selection.json`); Checkpoint (`artifacts/bcn_border_20261106/seed_42/candidate/training/run_20261106_175407/best_finetune_model.keras`); Resumable run (`artifacts/bcn_border_20261106/seed_42/candidate/training/run_20261106_175407`); Configuration (`artifacts/bcn_border_20261106/seed_42/candidate/training/run_20261106_175407/run_config.json`); Consumed exposure (`artifacts/bcn_border_20261106/seed_42/candidate/training/run_20261106_175407/sampling_exposure_consumed.json`).
