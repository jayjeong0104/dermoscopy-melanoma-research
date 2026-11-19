# Convergence and Image-Context Study

Status updated October 1, 2026 (EDT). The numerical study is complete; the
full-frame GPU follow-up is running. Live artifacts take precedence over this
dated note. Target: melanoma versus non-melanoma, not all cancer versus benign.

## What We Established

The earlier frozen-feature classifiers used fixed-epoch Adam fitting. Auditing
their saved weights against the exact training objective found incomplete
optimization. The objective is mean binary cross-entropy plus L2 times the sum
of squared coefficients, with an unpenalized intercept and training-only
standardization. At the same L2 = 0.01:

| Features | Previous objective, seeds 42 / 137 | Converged objective |
| --- | ---: | ---: |
| Incumbent | 0.123045 / 0.125712 | 0.117694 |
| PanDerm | 0.152756 / 0.146771 | 0.142853 |

Previous maximum absolute gradients were 0.0093 to 0.0195. The replacement
uses float64 L-BFGS-B, checks the full analytic gradient, and rejects a fit
unless the optimizer succeeds with maximum absolute gradient <= 1e-6.
Final fits from two starts agreed within 1.2e-6 in training probabilities.
This establishes an optimization weakness in those linear heads, not the
cause of every earlier CNN result. Lower training loss does not guarantee
better generalization.

`artifacts/convergence_recovery_20261001` preserves the experiment plan,
source fingerprints, numerical audits, coefficients, and validation report.
The original feature caches and retained image-model checkpoint are unchanged.
The L2 grid was 0.0001, 0.001, 0.01, 0.1, selected within the original grouped
training-only inner holdout. Incumbent, PanDerm, and concatenated features
were all fitted before the outer comparison. PanDerm was the training-only
nominated arm; the fusion results below must not be reclassified as a
preselected primary success after inspecting validation.

## Completed Development Results

Same 4,177 lesions, five group-separated threshold folds, original 95%
calibration target. AP is average precision, a summary of precision-recall
ranking; it is not the percentage of images correctly classified.

| Model | Precision | Sensitivity | False alarms | Missed melanomas | AP | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retained model | 20.40% | 94.83% | 1,073 | 15 | 0.5637 | 0.9319 |
| Converged incumbent head | 19.97% | 95.17% | 1,106 | 14 | 0.5518 | 0.9260 |
| Converged PanDerm head | 19.77% | 94.83% | 1,116 | 15 | 0.5064 | 0.9202 |
| Converged feature fusion | 21.88% | 94.48% | 978 | 16 | 0.6071 | 0.9399 |

Fusion improved ranking and removed 95 false alarms, but missed one additional
melanoma. The original primary screen failed: **retain the baseline**.
Neither independent-start stability nor a conditional paired precision interval
removes repeated-development-set selection bias.

A separately labeled exploratory threshold sweep is saved in
`exploratory_threshold_tradeoffs.json`. With both models calibrated to 96%,
both observed 95.52% sensitivity (13 misses): retained precision was 19.69%
with 1,130 false alarms, fusion precision was 20.72% with 1,060 false alarms.
That is a modest hypothesis-generating gain at matched observed sensitivity,
not independent confirmation or a retroactive pass of the original screen.

`fusion_research_head.keras` exports the converged fusion classifier to
TensorFlow. Reloaded predictions matched NumPy on 512 real training-feature
rows to maximum error 2.45e-15. Input is a 2,048-dimensional concatenation of
incumbent and center-crop PanDerm lesion embeddings, not a JPEG. It contains
no selected deployment threshold. This is a research artifact, not a promoted
replacement for `artifacts/melanoma_v1/run_20260822_111527/best_model.keras`.

## Controlled Full-Frame Follow-Up

### Paired Error Audit

`python audit_error_reduction.py` verifies completed prediction/report hashes,
reproduces the archived threshold policies, and compares exact lesion decisions
without retuning anything. Its outputs are in `artifacts/error_reduction_20261001`.
`error_review.csv` is a validation-only review queue, not training data or an
automatic relabeling list. No source images are opened, removed, or changed.

The fusion candidate fixed 345 prior false alarms but introduced 250 new ones.
It recovered 11 previously missed melanomas but newly missed 12 others; four
melanomas were missed by both models. Total errors fell from 1,088 to 994,
but this is not a uniform improvement:

| Source | Retained false alarms | Fusion false alarms | Retained melanoma misses | Fusion melanoma misses |
| --- | ---: | ---: | ---: | ---: |
| BCN20000 | 326 | 340 | 5 | 5 |
| DERM12345 | 334 | 229 | 2 | 9 |
| HAM10000 | 413 | 409 | 8 | 2 |

DERM12345 sensitivity fell from 61/63 (96.83%) to 54/63 (85.71%), while
HAM10000 sensitivity rose from 115/123 (93.50%) to 121/123 (98.37%). These
descriptive subgroup results do not identify a causal source artifact, but
they show why the aggregate gain cannot justify replacing the retained model.
New audit checks explicitly flag source-level increases in false alarms or
melanoma misses. They are diagnostic warnings, not a retroactive rewrite of
the completed study's promotion criteria or an independent significance test.

When the full-frame experiment finishes, apply the same audit to its fixed
candidate without changing the running, fingerprinted protocol:

```bash
python audit_error_reduction.py --experiment-dir artifacts/context_recovery_20261001 --candidate full_frame_fusion_start0 --output-dir artifacts/context_error_audit_20261001
```

The command refuses incomplete studies and changed input hashes. It reports
each model's original calibration target explicitly; it does not search for
a threshold that makes a candidate look better. Original promotion decisions
are preserved. Eight targeted audit tests passed, including hidden subgroup
regressions, row alignment, invalid decisions, and diagnosis-label consistency.
The full regression suite subsequently passed all 137 tests.

### Running Comparison

A fixed-seed training-only visual audit sampled 18 images across source and
MEL/NV/BKL strata. Some center crops cut off visible pigmented lesion regions in several cases. Some original images
already truncated lesions. Removed image area is not a measure of removed
lesion tissue. This is preprocessing QA, not a dermatologist review or proof
that cropping caused the performance deficit. No labels or images changed.
Audit pages and hashes are in `artifacts/convergence_recovery_20261001/crop_audit`.

The new run is `artifacts/context_recovery_20261001`:

- Predeclared candidate: incumbent features plus full-frame PanDerm features.
- Matched control: incumbent features plus original center-crop PanDerm features.
- Both arms have 2,048 features; the incumbent branch is unchanged.
- Full-frame preprocessing fits the whole image into 224 x 224 without changing
  aspect ratio, using mean-color padding. It trades crop removal for lower
  lesion resolution and padding, so the outcome is not guaranteed.
- All 19,328 training and 6,443 validation images contribute; no test inference.
- Choose L2 from 0.001, 0.01, 0.1 using three source/target-stratified grouped
  training folds. Require convergence and two-start probability agreement.
- Fix the follow-up calibration target at 96% before its outer comparison,
  explicitly informed by the prior development study. This is not a new test set.
- Both starts must pass the retained-model gate and conditional paired precision
  and specificity checks, while sensitivity, specificity, AP, and ROC AUC must
  not fall below the matched center-crop control. No automatic promotion.

The GPU extracts frozen PanDerm features in resumable, SHA-verified 256-image
chunks. Small classifiers then fit on CPU and export to TensorFlow. This is
not end-to-end encoder fine-tuning. During initial verification, driver PID
479 and extraction PID 494 were active and GTX 1650 utilization was 65%.
PIDs are historical observations, not permanent identifiers.

Watch `status.json`, `driver.log`, `extract.log`, and
`features/panderm_full_frame/progress.json` inside the new run directory.
The driver automatically writes `selection.json`, TensorFlow research heads,
`validation_report.json`, and `complete.json` when finished.

After an interruption, verify no driver or extraction child remains, then run
from WSL in the project directory:

```bash
bash launch_context_study.sh
```

The shared kernel lock and orphan-extractor check prevent overlapping recovery
jobs. Preserve fingerprinted source, original images, and completed chunks.
The I/O helper retries transient sharing errors without deleting prior files.
Do not bypass a changed-hash error. A completed run does not restart.

## Diagnosis-Aware Continuation

The paired audit identified substantial source-level regressions hidden by the
aggregate fusion gain. A single controlled follow-up is implemented in
`run_diagnosis_study.py`, with artifacts in `artifacts/diagnosis_recovery_20261001`.
It does not change the running context protocol or repeatedly search its outer
validation results for a favorable configuration.

The feature recipe is fixed in advance: incumbent plus full-frame PanDerm
embeddings. A binary logistic head is the matched control; an eight-category
softmax head is the predeclared candidate. Categories are AK, BCC, BKL, DF, MEL,
NV, SCC, VASC. Melanoma probability is the MEL output, not the sum of all cancer
categories. Existing diagnoses supervise the classifier; source labels are
used for grouping/evaluation, never as prediction inputs. Nothing is relabeled.

The hypothesis is that distinguishing the different non-melanoma categories
may help separate lookalikes. A multinomial head is an established classification
method, not a guarantee of better performance ([method documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)).
The historical image encoder already had auxiliary diagnosis supervision;
this experiment instead changes the converged classifier on frozen fused
features, so it is not claimed as the project's first use of diagnosis labels.

Five grouped, source/target-stratified training folds rotate through three
disjoint roles: 60% classifier fitting, 20% threshold calibration, 20% scoring.
Every training lesion is scored once per L2 configuration. Standardization
uses only fit rows. Both arms test L2 = 0.001, 0.01, 0.1 without class/source
weighting. Select within each arm by preferring at least 95% observed training
out-of-fold sensitivity in every source, then source-macro specificity and AP.
If no configuration meets that floor, report the limitation and select highest
worst-source sensitivity, then macro specificity and AP. No source-specific
thresholds are fitted, and no validation predictions determine the choice.

Final heads fit on all training lesions from starts 0 and 137. Require finite
converged objectives, maximum absolute gradient <= 1e-6, and probability
agreement <= 1e-4. The softmax head is convex but may still generalize poorly.
Both research heads export to TensorFlow, with save/reload predictions checked
on real training embeddings before opening outer validation. The softmax
export includes category scores and a fixed MEL selector; these are not
clinically calibrated diagnoses or a raw-image deployment package.

Outer evaluation retains the existing five group-separated threshold folds
and a fixed 96% calibration target. Both candidate starts must pass the original
retained-model gate, improve accuracy and precision, have a positive lower
conditional paired precision interval, and not increase either melanoma misses
or false alarms in any source. Recall, specificity, AP, and ROC AUC must also
not decrease versus the matched binary head. These strict development criteria
are declared for this follow-up, not retroactively applied to earlier protocols.
No automatic promotion or test inference is allowed.

Start or resume this dependency-bound continuation in WSL:

```bash
bash launch_diagnosis_study.sh
```

The launcher prepares and fingerprints the protocol, then queues one process
behind completion of the context study. It uses no GPU and does not extract
images again. Classifier fitting uses at most two CPU threads after acquiring
the shared training lock. A separate queue lock and orphan-child check prevent
duplicate fitting. A failed/stopped dependency, changed hashes, or a wait over
12 hours stops the continuation with an explicit error. This is a local process,
not a scheduled reboot-recovery service: after power loss, resume the dependency
first, then use the same launcher. Completed parameter fits are reused only
when feature/label hashes, configuration, and checkpoint hashes still match.

Read `status.json`, `queue.log`, `driver.log`, and `progress.json` in the new
directory. Final outputs include `selection.json`, TensorFlow research heads,
`validation_report.json` with paired/source-level audits, and `complete.json`.
An existing source dependency is not a new independent confirmation cohort.

## Verification and Limits

At completion of the original context implementation, the full Windows
regression suite passed **129 tests**, including analytic-gradient
checks, nonconvergence rejection, training-only normalization, grouped folds,
frame-preserving preprocessing, safe artifact I/O, and real TensorFlow export
and reload. Native Windows tests used CPU; GPU extraction runs under WSL.

After adding the diagnosis-aware continuation, the finalized full suite passed
**148 tests**. All **11 targeted diagnosis tests also passed in the real WSL
TensorFlow environment**, including analytic gradients, all-class convergence,
disjoint fit/calibration/scoring groups, source-aware selection, changed-label
cache rejection, a complete synthetic comparison, TensorFlow export/reload,
and completed-run resume. GPU access was intentionally disabled for these
small synthetic tests. Their scores are not project model-performance results.

Outer validation has been repeatedly inspected. The incumbent encoder already
saw the inner head-selection training groups. PanDerm pretraining overlap
cannot be exhaustively audited, and PH2/DERM have already informed development.
A genuinely independent, patient-separated confirmation cohort is still needed.
No clinical-readiness or 95%-accuracy claim follows from these experiments.
