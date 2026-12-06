# Dermoscopy Melanoma Research

A TensorFlow research baseline for **melanoma versus non-melanoma** in
dermoscopic images. Non-melanoma includes other skin cancers: a negative
prediction does **not** mean that a lesion is benign or that a person is healthy.

**Research prototype, not a diagnostic product.** Not validated for phone photos,
screening decisions, treatment decisions, or use without clinical assessment.
No claim of 95% overall accuracy or clinical readiness is made.

[![Three dermoscopy cohorts supply training and calibration groups. A TensorFlow EfficientNetV2-B1 CNN produces per-view logistic scores and an auxiliary training prediction. Pooled scores are thresholded per lesion. The natural-sampling reference detected 144 melanomas and produced 756 false alarms on development scoring.](docs/model-overview.png)](docs/model-overview.svg)

[Diagram credits and scoring source](docs/overview-assets/CREDITS.md)

## Quickstart: run the released model on your computer

Use this guide to score a dermoscopic JPEG on your CPU. The downloadable model is
**v0.1.0-research**. The diagram above shows the later development model, which
uses a different scoring recipe. You need 64-bit Python 3.12 and an internet
connection for setup. Prediction runs locally and requires no API key or GPU.

### 1. Get the code

With [Git](https://git-scm.com/downloads) installed, open PowerShell on Windows
or a terminal on Linux and run:

```sh
git clone https://github.com/jayjeong0104/dermoscopy-melanoma-research.git
cd dermoscopy-melanoma-research
```

Alternatively, use **Code → Download ZIP** on GitHub, extract it, and open a
terminal in the folder containing `predict_research.py`. Run all remaining
commands from that folder.

### 2. Install the Python environment

Install [Python 3.12](https://www.python.org/downloads/) first. Choose the
commands for your platform. They invoke the virtual environment's Python
directly, so activation is optional.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux (x86-64)**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

### 3. Install the trained checkpoint

Download the [v0.1 model ZIP (98 MB)](https://github.com/jayjeong0104/dermoscopy-melanoma-research/releases/download/v0.1.0-research/melanoma-effnetv2b1-v0.1.0-research.zip).
Open the ZIP and copy **`melanoma-effnetv2b1-v0.1.0-research.keras`** directly
into the repository's existing `models` folder, next to `model_manifest.json`.
Leave the `.keras` file intact. The prediction script verifies its SHA-256 before
loading it.

### 4. Run a prediction

Place one dermoscopic JPEG in the repository folder and name it `lesion.jpg`,
or substitute its quoted path in the command. To try a public example, save the
[original dermoscopy photograph by Braga et al.](https://commons.wikimedia.org/wiki/File:Superficial_spreading_melanoma_in_situ_on_dermoscopy.jpg)
as `lesion.jpg`.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe predict_research.py --images "lesion.jpg" --acknowledge-research-use
```

**Linux**

```bash
.venv/bin/python predict_research.py --images "lesion.jpg" --acknowledge-research-use
```

The command prints JSON in the terminal. `research_score` is the model's score
for the lesion. `melanoma_research_flag` is `true` when that score reaches the
archived `research_threshold` of **0.1**. This research flag does not establish
a diagnosis. For multiple JPEG views of **one lesion**, list them after a single
`--images` option, for example `--images "view1.jpg" "view2.jpg"`. Run the command
separately for different lesions.

If the script reports a missing checkpoint, check that the `.keras` file sits
directly inside `models/`. If it reports a hash mismatch, download a fresh copy
from the linked release.

## Archived Released Model

`melanoma-effnetv2b1-v0.1.0-research` is the archived EfficientNetV2B1 checkpoint
distributed by the existing release. It uses 300 x 300 RGB images, an image-only
binary head, and an auxiliary eight-category diagnosis head. The archived
research inference recipe uses unknown metadata, legacy eight-view augmentation,
a validation-selected output blend, temperature scaling, and threshold 0.1.
The pinned Keras 3.15.1 environment loads the archived serialization format.
For reproducibility, inference preserves the original `legacy_v1` eight-view
sequence, including its repeated orientation. The CLI has no validated
image-quality or out-of-distribution check.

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

### Specificity and melanoma sensitivity by skin tone

On November 29, we tested the downloadable v0.1 checkpoint on 4,648 biopsy-confirmed
primary lesions from MILK10k, using its published threshold of 0.1. It raised false
melanoma alarms on **35/65 (53.8%)** darker-tone non-melanomas and **330/1,198
(27.5%)** lighter-tone non-melanomas. The gap was **26.3 percentage points**
(95% CI 14.0–38.1). Other skin cancers count as non-melanomas for this endpoint.

| MILK10k skin tone (0 darkest, 5 lightest) | Specificity (correctly unflagged / non-melanomas) | Melanoma sensitivity (detected / melanomas) |
| --- | ---: | ---: |
| Darker (0–1) | 46.2% (30/65) | 93.3% (14/15) |
| Middle (2–3) | 79.6% (2,368/2,976) | 91.0% (262/288) |
| Lighter (4–5) | 72.5% (868/1,198) | 91.5% (97/106) |
| Overall | 77.0% (3,266/4,239) | 91.2% (373/409) |

All 15 darker-group melanomas were in category 1. The small sample leaves a
substantial sensitivity difference possible in either direction. The test held
the model fixed, so the contribution of training-data representation to the
false-alarm gap remains unknown.
[Results for all six tones, confidence intervals, and diagnosis-matched comparison](reports/v01_milk10k_skin_tone_20261129.md)

## Historical Results from the Exposed Lineage

These are archived observations from the exposed lineage, not independent
performance estimates:

| Evaluation protocol | Lesions | Accuracy | Precision | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical internal held-out split, eight-view calibrated recipe | 4,178 | 75.18% | 21.00% | 92.78% | 73.86% |
| Reused development reference, one-view fixed-blend group-cross-fitted thresholds | 4,177 | 73.95% | 20.40% | 94.83% | 72.40% |

Do not compare the two rows as an improvement or regression: their inference
and threshold protocols differ. The quickstart implements the
first recipe, not the cross-fitted development experiment. At the first recipe's
operating point, 270 melanomas were detected, 21 missed, and 1,016 non-melanomas
flagged. Average precision was 0.5799 and ROC AUC 0.9160.

See [MODEL_CARD.md](MODEL_CARD.md) and [reports/research_status.json](reports/research_status.json)
for the provenance correction and historical experiment records.

## November development results

### Skin-tone representation and specificity

In a November 27 MILK10k dermoscopy experiment, replacing 74 lighter-skin
fine-tuning examples with 74 darker-skin examples matched by pathology improved
specificity on darker skin in both training orders. Of 59 held-out darker-skin
non-melanomas, the model correctly cleared **7 → 15** in the primary run and
**8 → 11** in the repeat. Across all 409 melanomas, the same change increased
misses from **15 → 18** and **9 → 11**, respectively. Overall false alarms rose
in one run and fell in the other.

These training results describe the later natural-sampling development model.
[Study design, uncertainty and aggregate results](reports/skin_tone_representation_20261127.md)

### Contrast augmentation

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
The v0.1 download in the quickstart contains the archived model.

See [the aggregate development report](reports/development_progress_20261007.json)
and [the October 7 review](PIPELINE_REVIEW_20261007.md) for protocols and limitations.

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
For the November 8 contrast pilot, `fit_regime_audit.py` compares fitting and selection lesions,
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
