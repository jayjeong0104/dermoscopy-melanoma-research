# Precision Study, September 30, 2026

The current evidence supports a plateau in the tested training recipe, not a
proven limit of the task or the GTX 1650. This study investigates that plateau
and resumes the prepared PanDerm experiment, measuring precision together with
sensitivity. A new model improvement has not yet been established.

## Execution Status (Updated October 1)

The full experiment started on September 30, 2026. PanDerm completed extraction
for all 19,328 training and 6,443 validation images. Classifier fitting then
failed while replacing a history JSON in the OneDrive-backed directory. The
I/O-only fix and recovery record are described in `FOUNDATION_RECOVERY.md`.
Completed features and the first completed classifier configuration were kept;
only the unfinished small classifier fit restarted. Both PanDerm TensorFlow
classifier seeds subsequently completed their selected 60-epoch fits and outer
validation. The matched incumbent-feature extraction and both classifier fits
also completed. The final report was written October 1 at 00:56 UTC
(September 30 at 8:56 p.m. EDT). Neither arm passed the joint improvement gate.
No duplicate process was started after the chat interruption.

Live state is in `artifacts/foundation_recovery_20260909/status.json`; extraction
counts are in `features/panderm_base/progress.json` inside that directory.
`driver.log` records phase changes. The final result is `validation_report.json`.
These artifacts take precedence over this dated status note. Both arms are
complete. The current follow-up is documented in `CONVERGENCE_RECOVERY.md`:
convergence-checked feature fusion is complete, and a full-frame GPU extraction
study is running in `artifacts/context_recovery_20261001`.

If interrupted, check that no experiment process remains active, then use
`bash launch_foundation_experiment.sh` from WSL in the project directory.
It verifies and resumes existing feature chunks rather than discarding them.
Do not change the fingerprinted experiment code while a run is active. The
retained checkpoint and original images are unchanged.

## Findings Before the New Experiment

The retained model's fixed development evaluation contains 4,177 lesions:
275 detected melanomas, 15 missed melanomas, 1,073 false positive flags, and
2,814 correctly rejected non-melanomas. This gives 20.40% precision at 94.83%
sensitivity. Only 6.94% of the evaluation lesions are melanoma, so false alarms
among the much larger negative group strongly affect precision.

The 1,073 false alarms include 733 nevi and 169 benign keratoses: 902 total,
or 84.1%. The false-positive rates are 25.0% among nevi and 51.2% among benign
keratoses. This establishes where errors concentrate; it does not establish
that their labels are wrong. No images have been removed or relabeled.

False-positive rates differ by source. Source differences can reflect clinical
case mix, lesion difficulty, or image acquisition. They do not by themselves
prove that the network learned camera artifacts.

Training contains 19,328 photographs but only 874 distinct melanoma lesions
(2,567 melanoma photographs). Thus total image count is not equivalent to
independent positive-case diversity. This is a constraint, not proof that a
particular number of additional images would fix performance.

The old model trained with 45% positive sampling, focal loss, and an auxiliary
diagnosis head. These choices alter optimization and score calibration. A
monotonic calibration or prior correction cannot improve the ranking of the
examples, so it cannot by itself repair the precision-recall curve. The matched
classifier comparison tests whether a simpler head helps on the existing features.

Recent experiments mainly reused the same encoder, with one head epoch and two
fine-tuning epochs of 1,000 batches each. This was 12,000 sampled image draws,
not three complete passes over all training photographs. Those experiments
tested local changes; they do not establish each architecture's best performance.

One frozen-normalization checkpoint improved precision from 20.40% to 21.50%
and reduced false alarms from 1,073 to 997, but it missed 17 melanomas instead
of 15. The lesion-sampling checkpoint had 20.19% precision and missed 16.
There were small ranking gains, but no reliable joint improvement under the
existing sensitivity requirement. These are comparable development results,
not independent confirmations or general conclusions about sampling methods.

## Why a Threshold Change Is Insufficient

Exploratory group-separated threshold calculations on the retained scores show:

| Calibration sensitivity target | False alarms | Missed melanomas |
| --- | ---: | ---: |
| 90% | 672 | 33 |
| 95% | 1,073 | 15 |
| 97% | 1,363 | 8 |
| 99% | 2,241 | 3 |

The requested target is calibrated on other groups; the observed sensitivity
can differ. These are diagnostic tradeoffs, not new settings deployed to users.
At the same 275 true positives, 50% precision would require at most 275 false
positives. This illustrates the scale of the needed ranking improvement.

## Improvement Experiment

Use the already downloaded PanDerm-Base dermatology encoder as a frozen feature
extractor, then train a small TensorFlow classifier. Compare against the trained
EfficientNet backbone with the identical classifier-selection procedure. Use all
original training photographs, averaged into lesion embeddings, and select head
settings only within the original training split. Run both classifier seeds.

This comparison distinguishes useful representation/classifier recipes. The
encoders have different pretraining and image preprocessing, so it does not
isolate a single causal factor. The existing encoder already saw the classifier's
inner holdout in earlier training; inner scores select head settings and must
not be interpreted as independent encoder-performance estimates.

The saved protocol is `artifacts/foundation_recovery_20260909/experiment_plan.json`.
Its criteria and held-out identities remain unchanged. The retained checkpoint
is preserved. A result is not called a precision improvement at maintained
sensitivity unless both measurements support that claim.

## Reproduction and Interpretation

### Completed PanDerm Results

The repaired run selected L2 = 0.01 and 60 epochs using the training-only inner
holdout. Both final seeds were fit before outer validation was opened. On the
same fixed 4,177 development lesions and cross-fitted threshold protocol:

| Model | Precision | Sensitivity | False alarms | Missed melanomas | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retained model | 20.40% | 94.83% | 1,073 | 15 | 0.5637 |
| PanDerm seed 42 | 18.53% | 94.83% | 1,209 | 15 | 0.4493 |
| PanDerm seed 137 | 18.18% | 95.17% | 1,242 | 14 | 0.4697 |
| Incumbent features seed 42 | 19.28% | 95.52% | 1,160 | 13 | 0.5639 |
| Incumbent features seed 137 | 19.87% | 94.83% | 1,109 | 15 | 0.5270 |

This frozen PanDerm-Base plus linear-classifier recipe did not improve
precision. Seed 42 produced 136 more false alarms with no additional melanoma
detections. Seed 137 detected one additional melanoma but produced 169 more
false alarms. Neither candidate should replace the retained reference. These
results do not establish the performance limit of other PanDerm architectures,
fine-tuning strategies, or preprocessing recipes.

The completed matched control selected L2 = 0.01 and 76 epochs. It also failed
the joint improvement gate. No new test-set inference has been performed.

The October 1 numerical audit found that these fixed-epoch Adam classifiers
were not close to their regularized training objective's optimum. Converged
logistic fitting reduced that objective and removed substantial start variance.
A combined-feature classifier improved average precision to 0.6071 and reduced
false alarms to 978, but missed 16 melanomas rather than 15 under the original
policy. This is a ranking gain, not a passed high-sensitivity improvement screen.
The results and explicitly exploratory threshold tradeoffs are preserved in
`CONVERGENCE_RECOVERY.md`; the prior failed experiment has not been rewritten.

Run `python study_precision.py` to regenerate:

- `artifacts/precision_study_20260930/precision_study.json`
- `artifacts/precision_study_20260930/error_composition.csv`
- `artifacts/precision_study_20260930/precision_recall.png`

The script validates archived prediction hashes, aligns exact lesion and patient
group identities, and adds candidate results when their completed reports exist.
Paired precision intervals resample whole split groups. These intervals are
conditional on fixed predictions and thresholds; they do not undo repeated
development-set inspection or account for the full model-selection process.

The project task is melanoma versus non-melanoma. Non-melanoma includes BCC and
SCC and must not be presented as equivalent to healthy skin. PanDerm's private
pretraining identities cannot be exhaustively checked for overlap. A promising
result still needs an independently sourced confirmation cohort.

Primary references: [PanDerm paper](https://www.nature.com/articles/s41591-025-03747-y),
[official encoder implementation](https://github.com/SiyuanYan1/PanDerm), and
[threshold tuning documentation](https://scikit-learn.org/stable/modules/classification_threshold.html).
