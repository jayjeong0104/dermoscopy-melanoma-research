# Dermoscopy Melanoma Research

A TensorFlow research baseline for **melanoma versus non-melanoma** in
dermoscopic images. Non-melanoma includes other skin cancers: a negative
prediction does **not** mean that a lesion is benign or that a person is healthy.

**Research prototype, not a diagnostic product.** Not validated for phone photos,
screening decisions, treatment decisions, or use without clinical assessment.
No claim of 95% overall accuracy or clinical readiness is made.

## Archived Released Model

`melanoma-effnetv2b1-v0.1.0-research` is the archived EfficientNetV2B1 checkpoint
distributed by the existing release. It uses 300 x 300 RGB images, an image-only
binary head, and an auxiliary eight-category diagnosis head. The archived
research inference recipe uses unknown metadata, legacy eight-view augmentation,
a validation-selected output blend, temperature scaling, and threshold 0.1.

The 144,230,612-byte original checkpoint is distributed as a **release asset**,
not in Git history. `models/model_manifest.json` records its exact SHA-256 and
inference configuration. No dataset, patient-level table, or PanDerm checkpoint
is included.

**Provenance correction (October 2026):** an ancestor of this warm-started
checkpoint trained on 3,053 images in its later validation split and 3,138 images
in its later test split. Its historical results cannot establish performance on
independent holdouts. Grouping the descendant's splits does not remove that
earlier exposure. The published artifact and inference recipe remain unchanged
for historical reproducibility; this code update does not publish newer weights.

## Historical Results from the Exposed Lineage

These are archived observations from the exposed lineage, not independent
performance estimates:

| Evaluation protocol | Lesions | Accuracy | Precision | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical internal held-out split, eight-view calibrated recipe | 4,178 | 75.18% | 21.00% | 92.78% | 73.86% |
| Reused development reference, one-view fixed-blend group-cross-fitted thresholds | 4,177 | 73.95% | 20.40% | 94.83% | 72.40% |

Do not compare the two rows as an improvement or regression: their inference
and threshold protocols differ. The inference command below implements the
first recipe, not the cross-fitted development experiment. At the first recipe's
operating point, 270 melanomas were detected, 21 missed, and 1,016 non-melanomas
flagged. Average precision was 0.5799 and ROC AUC 0.9160.

See [MODEL_CARD.md](MODEL_CARD.md) and [reports/research_status.json](reports/research_status.json)
for the provenance correction and historical experiment records.

## November development results

The objective is to reduce false alarms while detecting at least 95% of melanomas
in dermoscopy. In the November 8 pilot, symmetric contrast augmentation caught
all 145 melanomas on the scored development split and produced 79 extra false
alarms relative to the matched control. The team rejected the candidate.

| On 2,132 scored lesions | Melanomas detected | False alarms | Specificity | Precision | Accuracy | Balanced accuracy | PR-AUC (AP) | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 145/145 | 815 | 58.98% | 15.10% | 61.77% | 79.49% | 0.4319 | 0.9117 |
| Selected contrast candidate | 145/145 | 894 | 55.01% | 13.96% | 58.07% | 77.50% | 0.4095 | 0.8988 |
| Longer natural-sampling reference | 144/145 | 756 | 61.95% | 16.00% | 64.49% | 80.63% | 0.5675 | 0.9348 |

Each model's threshold was fixed on separate calibration groups. The candidate
corrected 17 existing false alarms and added 96 across the three sources.
In BCN it retained all 257 control false alarms and added 27. The control also
flagged 1,000 of 1,376 directly sampled BCN non-melanomas during the fitting
audit. This points to overlapping melanoma and non-melanoma scores even on
familiar lesions. The cause of that overlap remains unresolved.

The [experiment history and error analysis](reports/development_findings_20261108.md)
explains the fitting audit, the selection and scoring results, and why each
candidate was accepted or rejected. The [study reports](reports/studies/)
give the protocols and source-level results. The [aggregate results in JSON](reports/contrast_development_20261108.json)
include each threshold, confusion matrix, and paired bootstrap interval. These cohorts have been used in
development. Their results do not establish performance in a new clinic.

## October development comparison

The current research objective is 95% melanoma sensitivity with fewer false
alarms in clinical dermoscopy. New runs avoid the known contaminated local
warm-start lineage. The October comparison used 4,177
reused development lesions with group-separated threshold calibration and scoring.

| Development checkpoint | Detected / 290 melanomas | False alarms | Sensitivity | Specificity | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean reference | 274 | 1,284 | 94.48% | 66.97% | 17.59% |
| Revised sampling reference | 276 | 1,056 | 95.17% | 72.83% | 20.72% |

The revised sampling run became the **development reference**, with 228
fewer false alarms in this comparison. Gains vary by source: DERM12345 sensitivity
fell from 96.83% to 92.06%. Validation has informed checkpoint selection and
repeated experiments; these results are not an independent clinical confirmation
or a demonstrated 95% sensitivity floor across sources. The fixed feature-head
follow-ups did not improve on this reference while meeting the overall target.
The v0.1 download below still contains the archived model, not this newer run.

See [the aggregate development report](reports/development_progress_20261007.json)
and [the October 7 review](PIPELINE_REVIEW_20261007.md) for protocols and limitations.

## Run Research Inference

Use Python 3.12. CPU inference works; NVIDIA GPU use with current TensorFlow on
Windows uses WSL2. The dependency file records the tested CPU environment.
Keras 3.15.1 is pinned to the checkpoint's serialization version; TensorFlow's
minimum Keras dependency alone is not sufficient to load this artifact.

```bash
python -m venv .venv
# Activate the environment using your operating system's usual command.
python -m pip install -r requirements.txt
```

Download `melanoma-effnetv2b1-v0.1.0-research.zip` from the repository's
`v0.1.0-research` release, and extract it into `models/`. Then run:

```bash
python predict_research.py --images /path/to/dermoscopic-lesion.jpg --acknowledge-research-use
```

Multiple `--images` arguments must depict **the same lesion**; they are aggregated
into one research score. Only JPEG input is supported by this reproducibility
entry point. It performs no validated image-quality or out-of-distribution check.
It does not upload images or contact a server. Output is a research flag, not a
diagnosis or a calibrated estimate of an individual's cancer risk.

The command refuses a checkpoint whose SHA-256 differs from the archived model.
It deliberately preserves the archived `legacy_v1` transform sequence, including
its duplicate orientation, instead of silently changing evaluated preprocessing.

## Training and Tests

The reviewed training, data-preparation, evaluation, and experiment source is
included for inspection. Obtain data separately from its original providers
under their terms; see [DATA_SOURCES.md](DATA_SOURCES.md). Configure your own
manifest and grouped split files. Example:

```bash
python train_multitask.py --manifest data/combined_manifest.csv --binary-target melanoma --backbone efficientnetv2b1 --image-size 300 --output-root artifacts/research_run
python -m unittest discover -p 'test_*.py' -q
```

The original October 2 publication verification passed 151 unit tests and a
local CPU inference smoke check of the archived checkpoint. See
[software verification](reports/software_verification.json) for dated check
results. Software checks establish packaging functionality, not new medical
performance evidence.

The October 9 source update passed all 263 discovered tests on native Windows
CPU. The verification report records the actual dependency versions and test
log checksum. No new dataset inference or model release was performed.

For the November publication, Windows CPU discovery ran 847 tests with zero
failures or errors and reported 11 skips. Some checks require original run
evidence, the pinned WSL runtime or permission to create symlinks. Five
additional MILK10k image-overlap tests passed. The
[software verification record](reports/software_verification.json) gives the
commands and environment.

This example starts a new experiment; it is **not** a claim of reproducing the
archived checkpoint. That run was warm-started from an earlier local checkpoint.
Full historical reconstruction needs those artifacts and the original split
assignments, neither of which is included. Recovery scripts require their
explicitly named local run artifacts and are not turnkey downloads.
The shell launchers preserve the original local experiment layout; inspect and
adapt their paths before running them. Optional GPU dependencies are separate
in `requirements-gpu.txt`; release packaging is verified on CPU.

The historical diagnosis-aware continuation stopped at an optimizer iteration
limit before final validation. The convergence check has since been repaired,
but that study was not resumed because its features inherit the exposed lineage.
It is not a validated replacement.

The November studies used a separate [Linux/WSL GPU environment](requirements-study-gpu.txt).
For the latest pilot, `fit_regime_audit.py` compares fitting and selection lesions,
`augmentation_preprocessing_audit.py` checks the image pipeline, and
`contrast_correction_study.py` orchestrates the matched runs. Archived study
drivers expect the named local manifests, calibration groups, image files and
checkpoints. Aggregate reports can be inspected directly from a fresh checkout.

Four public test modules run their synthetic checks when private study files are
absent. The [original test modules](reproducibility/original_tests/) preserve the
exact bytes used in historical verification. To replay those checks with the
original local evidence, copy the four originals to their same-named paths at
the root of a separate checkout. The [source manifest](reports/source_manifest.json)
records both sets of hashes.

## Access and Licensing

The project's original code, tests, scripts and documentation are licensed under
the [Apache License, Version 2.0](LICENSE) (`Apache-2.0`). You may use, modify
and redistribute them, including commercially, under the license terms.
Model weights, datasets and third-party components have separate terms. See
[rights and permissions](LICENSE_STATUS.md) and [data sources](DATA_SOURCES.md).

No images or patient-level predictions should be submitted in issues. Report
software problems with synthetic examples and aggregate results instead.
