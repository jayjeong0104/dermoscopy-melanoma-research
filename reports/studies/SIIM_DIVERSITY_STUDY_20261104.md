# SIIM diversity study results

The SIIM pilot did not pass the preregistered success criteria. The conditional repeat seeds were not run. The target is melanoma versus non-melanoma in clinical dermoscopy, with at least 95% sensitivity and fewer false alarms. These are reused development results; no clinical deployment or model replacement follows automatically.

Study completed 2026-11-04T17:46:27.253789+00:00. Frozen experiment plan (`artifacts/siim_diversity_20261104/experiment_plan.json`); completion and decision (`artifacts/siim_diversity_20261104/study_result.json`).

## Evaluation and comparison

Both new arms start from ImageNet and use the same architecture, patient-aware sampling structure, initialization seed, training budget, and inner model-selection cohort. The intervention replaces 25% of each class's base-source exposure with SIIM data. Only the matched control isolates that intervention. The natural reference also differs in training duration, sampling allocation, and checkpoint-selection data.

Original training groups are split 80% for fitting and 20% for checkpoint selection. Original validation groups are split once into calibration and scoring. Each model receives a threshold fitted only on calibration at 97.5% empirical sensitivity; scored sensitivity must still reach 95%. Scores use one image view and sigmoid of the mean clipped image logits per recorded lesion ID, without blend or temperature search. The natural reference was historically selected on this reused validation cohort.

| Role | Source | Recorded lesion IDs | Melanoma IDs | Split groups | Known positive patients |
| --- | --- | --- | --- | --- | --- |
| calibration | BCN20000 | 357 | 52 | 357 | unavailable |
| calibration | DERM12345 | 941 | 31 | 101 | 8 |
| calibration | HAM10000 | 747 | 62 | 747 | unavailable |
| model_selection | BCN20000 | 429 | 63 | 429 | unavailable |
| model_selection | DERM12345 | 1143 | 36 | 120 | 8 |
| model_selection | HAM10000 | 897 | 74 | 897 | unavailable |
| scored | BCN20000 | 358 | 52 | 358 | unavailable |
| scored | DERM12345 | 1027 | 32 | 101 | 7 |
| scored | HAM10000 | 747 | 61 | 747 | unavailable |

DERM lesion IDs are image proxies. Its 32 scored melanoma IDs come from 7 known patients; calibration has 31 IDs from 8 patients. A single additional missed DERM ID exceeds the 3-percentage-point source limit. HAM and BCN lack complete patient identity. Partition and identity audit (`artifacts/siim_diversity_20261104/data/data_audit.json`).

## Matched scored results

Confusion matrices are [[TN, FP], [FN, TP]]. A false positive means non-melanoma, which includes some other skin cancers. AP is average precision; ROC AUC summarizes ranking. These metrics use the fixed thresholds on scored groups, not thresholds optimized on those groups.

### Seed 42

| Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched control | 100.00% | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 | [[1172, 815], [0, 145]] |
| SIIM addition | 100.00% | 47.81% | 12.27% | 51.36% | 73.91% | 0.3625 | 0.8838 | [[950, 1037], [0, 145]] |
| Natural reference | 99.31% | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 | [[1231, 756], [1, 144]] |

| Source | Arm | Sensitivity | Specificity | Precision | Accuracy | Balanced accuracy | AP | ROC AUC | Confusion matrix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCN20000 | Matched control | 100.00% | 16.01% | 16.83% | 28.21% | 58.01% | 0.4495 | 0.8137 | [[49, 257], [0, 52]] |
| BCN20000 | SIIM addition | 100.00% | 4.90% | 15.16% | 18.72% | 52.45% | 0.3881 | 0.7633 | [[15, 291], [0, 52]] |
| BCN20000 | Natural reference | 100.00% | 6.86% | 15.43% | 20.39% | 53.43% | 0.5555 | 0.8658 | [[21, 285], [0, 52]] |
| DERM12345 | Matched control | 100.00% | 70.55% | 9.85% | 71.47% | 85.28% | 0.5353 | 0.9575 | [[702, 293], [0, 32]] |
| DERM12345 | SIIM addition | 100.00% | 52.26% | 6.31% | 53.75% | 76.13% | 0.3817 | 0.9040 | [[520, 475], [0, 32]] |
| DERM12345 | Natural reference | 96.88% | 81.91% | 14.69% | 82.38% | 89.39% | 0.6923 | 0.9709 | [[815, 180], [1, 31]] |
| HAM10000 | Matched control | 100.00% | 61.37% | 18.71% | 64.52% | 80.69% | 0.3713 | 0.8852 | [[421, 265], [0, 61]] |
| HAM10000 | SIIM addition | 100.00% | 60.50% | 18.37% | 63.72% | 80.25% | 0.3548 | 0.8802 | [[415, 271], [0, 61]] |
| HAM10000 | Natural reference | 100.00% | 57.58% | 17.33% | 61.04% | 78.79% | 0.5139 | 0.9125 | [[395, 291], [0, 61]] |

Frozen thresholds: Matched control 0.14263248; SIIM addition 0.23967712; Natural reference 0.014498811. Aggregate metrics and source breakdown (`artifacts/siim_diversity_20261104/seed_42/report.json`); frozen operating policy (`artifacts/siim_diversity_20261104/seed_42/frozen_operating_policy.json`).

## Success criteria and uncertainty

The SIIM arm must reduce false positives by at least 20% against both comparators while detecting at least 95% of scored melanomas, adding no total misses, and improving overall and balanced accuracy. Every source must lose at most 3 percentage points of sensitivity and at most one detection, whichever is stricter; specificity may fall by at most 3 points. A partial gain against only the matched control does not authorize expansion.

| Seed | Comparator | FP reduction | Joint gate | Failed checks |
| --- | --- | --- | --- | --- |
| 42 | Matched control | -27.24% | fail | false positives reduced at least 20 percent; overall accuracy strictly higher; balanced accuracy strictly higher; all source regression limits pass; BCN20000: specificity loss at most 3pp; DERM12345: specificity loss at most 3pp |
| 42 | Natural reference | -37.17% | fail | false positives reduced at least 20 percent; overall accuracy strictly higher; balanced accuracy strictly higher; all source regression limits pass; DERM12345: specificity loss at most 3pp |

| Seed | Comparator | Sensitivity change 95% CI | Specificity change 95% CI | Accuracy change 95% CI | Balanced accuracy change 95% CI | Valid replicates |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | -5.59 to +3.82 pp | -26.60 to +3.86 pp | -24.69 to +3.44 pp | -12.94 to -0.08 pp | 2000 |
| 42 | Natural reference | -4.65 to +10.81 pp | -37.78 to +2.96 pp | -34.90 to +2.56 pp | -16.62 to -0.02 pp | 2000 |

Intervals resample calibration and scoring groups separately, pair all arms within each draw, and refit the 97.5% calibration threshold in each bootstrap replicate. They condition on fitted models and do not account for prior development selection. Repeated seeds are not pooled as independent copies of the same patients. The repeat rule requires each seed's primary/source gates and positive specificity interval, plus a mean paired false-positive reduction of at least 20% against both comparators.

Completed seeds: 42. Unattempted conditional seeds: 137, 314. Saved study decision (`artifacts/siim_diversity_20261104/study_result.json`).

## Remaining bottleneck

Seed 42 failed against Matched control: false positives reduced at least 20 percent, overall accuracy strictly higher, balanced accuracy strictly higher, all source regression limits pass; against Natural reference: false positives reduced at least 20 percent, overall accuracy strictly higher, balanced accuracy strictly higher, all source regression limits pass.

Despite meeting the scored sensitivity target, seed 42 produced 1037 false positives and failed the required reduction against Matched control, Natural reference. Specificity at high recall remains insufficient under the frozen policy; this result alone does not separate ranking limitations from conservative calibration, and no scored-data threshold adjustment was made.

Seed 42's lowest source specificity was BCN20000 at 4.90% (291 false positives). The largest source miss count was BCN20000 0/52, DERM12345 0/32, HAM10000 0/61 melanoma IDs. Counts reflect the recorded lesion units and the patient-group limitations above.

Budget observation: seed 42 Matched control selected finetune epoch 3; its best fine-tuning epoch was 3/4, before the last planned epoch; seed 42 SIIM addition selected head epoch 2; its best fine-tuning epoch was 1/4, before the last planned epoch. A best checkpoint at the budget boundary is an observation, not evidence that more training would improve the scored outcome. This short pilot does not rule out a benefit from SIIM with longer training; the declared stopping rule still applies.

## Training stages and measured compute

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Best epoch | Selection specificity | Selected stage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | head | 2 | 2000 | 500 | 0 | 2 | 0.6193 | no |
| 42 | Matched control | finetune | 4 | 4000 | 999 | 1 | 3 | 0.6498 | yes |
| 42 | SIIM addition | head | 2 | 2000 | 500 | 0 | 2 | 0.6368 | yes |
| 42 | SIIM addition | finetune | 4 | 4000 | 999 | 1 | 1 | 0.5758 | no |

Checkpoint selection uses direct-head specificity at 95% sensitivity on the inner selection cohort. Ties retain the earliest epoch and then the head stage. Dynamic loss scaling may skip optimizer applications; consumed microbatches and applied updates are recorded separately.

| Seed | Arm | Phase | Attempt | Started UTC | Finished UTC | Minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | training | 1 | 2026-11-04T16:27:54.116709+00:00 | 2026-11-04T16:55:58.411923+00:00 | 28.08 | complete |
| 42 | Matched control | calibration | 1 | 2026-11-04T17:27:08.065361+00:00 | 2026-11-04T17:32:22.981439+00:00 | 5.34 | complete |
| 42 | Matched control | scoring | 1 | 2026-11-04T17:36:36.456454+00:00 | 2026-11-04T17:41:28.597982+00:00 | 4.95 | complete |
| 42 | SIIM addition | training | 1 | 2026-11-04T16:56:04.064035+00:00 | 2026-11-04T17:27:02.219734+00:00 | 31.26 | complete |
| 42 | SIIM addition | calibration | 1 | 2026-11-04T17:32:24.333733+00:00 | 2026-11-04T17:36:32.881463+00:00 | 4.21 | complete |
| 42 | SIIM addition | scoring | 1 | 2026-11-04T17:41:29.890926+00:00 | 2026-11-04T17:46:01.693140+00:00 | 4.61 | complete |

The historical natural reference consumed 77,312 microbatches. Each new arm has a budget of 24,000 image draws over 2 head and 4 fine-tuning epochs. Its lower compute budget and changed sampling/selection policy make the natural reference an absolute performance target, not the isolated causal comparator. Recorded attempt durations do not fill gaps from crashes that left no finish timestamp.

Configuration: EfficientNetV2B1, 300-pixel input, physical batch 4, accumulation 4, mixed-float16, LayerNorm heads, binary cross-entropy, auxiliary diagnosis weight 0.25, unknown metadata using a shared saved training median, and one inference view. Frozen arguments and package versions (`artifacts/siim_diversity_20261104/experiment_plan.json`).

## Data exposure and independence

| Seed | Arm | Source | Non-melanoma draws | Melanoma draws |
| --- | --- | --- | --- | --- |
| 42 | Matched control | BCN20000 | 5048 | 2602 |
| 42 | Matched control | DERM12345 | 1588 | 362 |
| 42 | Matched control | HAM10000 | 11364 | 3036 |
| 42 | SIIM addition | BCN20000 | 3786 | 1952 |
| 42 | SIIM addition | DERM12345 | 1191 | 271 |
| 42 | SIIM addition | HAM10000 | 8523 | 2277 |
| 42 | SIIM addition | SIIM_ISIC_2020 | 4500 | 1500 |

| Seed | Arm | Total draws | Patient units visited | Patient units available | Effective patient units expected | Maximum draws per unit | Lesion IDs visited | Lesion IDs available | Images without patient IDs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Matched control | 24000 | 5621 | 5782 | 4609.1 | 21 | 6377 | 10058 | 10732 |
| 42 | SIIM addition | 24000 | 7286 | 7838 | 6263.5 | 19 | 10374 | 42751 | 10732 |

Patient units use known patient identity and fall back to lesion IDs where patient IDs are missing. Effective units summarize the planned sampling distribution; they are not counts of independent patients. Unsupported diagnoses remain masked in the auxiliary head while binary non-melanoma labels remain usable.

The prepared SIIM addition contains 32,693 images, including 581 melanoma IDs from 428 known positive patients. Existing exact deduplication covers 433 byte-identical groups and excludes 433 redundant images. Retained SIIM has 0 known exact hash overlaps and 0 image-ID overlaps with the base cohort. Source-specific identifiers do not establish globally distinct people or rule out transformed copies.

Acquisition resolution remains associated with SIIM labels; fixed source exposure does not remove this possible shortcut. The largest retained resolution groups are:

| SIIM resolution | Images | Melanoma images | Melanoma fraction |
| --- | --- | --- | --- |
| 6000 x 4000 | 14277 | 21 | 0.15% |
| 1872 x 1053 | 7534 | 130 | 1.73% |
| 640 x 480 | 4147 | 91 | 2.19% |
| 5184 x 3456 | 3412 | 72 | 2.11% |
| 3264 x 2448 | 1483 | 92 | 6.20% |
| 4288 x 2848 | 729 | 47 | 6.45% |

Source, class, diagnosis supervision, and resolution draw counts are preserved in each run's consumed exposure artifact. No eligible untouched independent confirmation cohort is established by the available records.

## Previous experiments and provenance

Earlier clean feature heads, fusion, and the fixed ensemble used 4,177 reused development lesion IDs and five-fold calibration at 95%. Their operating counts are not directly comparable to this study's separate scoring subset and 97.5% calibration target. The corrected B1 head produced more false alarms than the natural reference; corrected B1 plus PanDerm and the fixed equal ensemble missed the overall 95% sensitivity target.

| Earlier candidate | Sensitivity | False positives | Missed melanomas | AP |
| --- | --- | --- | --- | --- |
| Natural reference | 95.17% | 1056 | 14 | 0.4930 |
| Corrected B1 head | 95.52% | 1158 | 13 | 0.4826 |
| Corrected B1 plus PanDerm | 94.83% | 1060 | 15 | 0.5575 |
| Fixed equal checkpoint ensemble | 94.83% | 1038 | 15 | 0.4986 |

Historical comparison (`artifacts/progress_review_20261007/natural_comparison_v2/development_report.json`); baseline verification and completed experiment inventory (`artifacts/siim_diversity_20261104/baseline/baseline_verification.json`). The archived v0.1 release has a different checkpoint and contaminated local ancestry; it is not the natural development reference.

The later frozen-feature study also tested a head on natural-checkpoint features, a natural-feature plus PanDerm head, and a corrected pure PanDerm head. All three missed the overall 95% sensitivity target, so none surpassed the natural checkpoint while satisfying that target. All 36 fits converged; the negative operating results therefore were not unfinished optimizer runs. This bounded family of head changes did not establish a general limit on representation learning. [October 7 completed experiment review](../../PIPELINE_REVIEW_20261007.md).

| Checkpoint | SHA256 |
| --- | --- |
| Natural reference | c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f |
| Seed 42 Matched control | 59de91d1848c5f4ee5fb5b2381a4b14788da6ec2a327a71a0b1f097cde63abca |
| Seed 42 SIIM addition | e97554262a8b4d4c2abb3e67e6387077e5d2fb64d8e01fb83aacde545de24fec |

Software runtime: tensorflow 2.21.0; keras 3.15.1; numpy 2.5.2; pandas 3.0.5; scipy 1.18.0; scikit-learn 1.9.0; Pillow 12.3.0; h5py 3.14.0.

Preparation verified SHA256 and file size for all 52,021 fitting/model-selection image files, totaling 33,786,732,758 bytes. It did not open original validation or test images; the later calibration/scoring workers separately verify their eligible image bytes before decoding. Preparation completion (`artifacts/siim_diversity_20261104/data/data_complete.json`); preparation regression checks (`artifacts/siim_diversity_20261104/preparation_tests.log`).

Software checks: 302 tests in the native full suite (passed), and 33 tests in the final WSL focused suite (passed). These are separate runs with overlapping tests, not additive unique-test counts. Before final layer RNG fingerprint and consumed-budget refinements; final sampler tests cover those refinements. Software verification and log hashes (`artifacts/siim_diversity_20261104/software_verification.json`).

Completed artifacts and their recorded SHA256 bindings were checked before rendering. Study completion (`artifacts/siim_diversity_20261104/study_complete.json`); report input provenance (`artifacts/siim_diversity_20261104/report_provenance.json`).

Seed 42, Matched control: checkpoint selection (`artifacts/siim_diversity_20261104/seed_42/control/selection.json`); run configuration (`artifacts/siim_diversity_20261104/seed_42/control/training/run_20261104_113020/run_config.json`); consumed exposure (`artifacts/siim_diversity_20261104/seed_42/control/training/run_20261104_113020/sampling_exposure_consumed.json`); training completion (`artifacts/siim_diversity_20261104/seed_42/control/training_complete.json`); calibration inference (`artifacts/siim_diversity_20261104/seed_42/control/calibration/inference_complete.json`); scoring inference (`artifacts/siim_diversity_20261104/seed_42/control/scoring/inference_complete.json`).

Seed 42, SIIM addition: checkpoint selection (`artifacts/siim_diversity_20261104/seed_42/siim/selection.json`); run configuration (`artifacts/siim_diversity_20261104/seed_42/siim/training/run_20261104_120100/run_config.json`); consumed exposure (`artifacts/siim_diversity_20261104/seed_42/siim/training/run_20261104_120100/sampling_exposure_consumed.json`); training completion (`artifacts/siim_diversity_20261104/seed_42/siim/training_complete.json`); calibration inference (`artifacts/siim_diversity_20261104/seed_42/siim/calibration/inference_complete.json`); scoring inference (`artifacts/siim_diversity_20261104/seed_42/siim/scoring/inference_complete.json`).
