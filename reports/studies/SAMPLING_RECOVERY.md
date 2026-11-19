# Lesion-exposure experiment

## Technical assessment

The preserved CNN is a useful research baseline, not a demonstrated high-performance screening model. In the latest batch-4 single-view development evaluation its ROC AUC was 0.93186 and average precision 0.56374. At the cross-fitted operating policy it detected 275/290 melanomas, with 1,073 false positives among 3,887 non-melanoma lesions. These are development results, not independent clinical estimates.

The frozen-normalization first fine-tune improved average precision to 0.57179 and ROC AUC to 0.93485 but detected 273/290 melanomas. A retrospective 1,000-resample paired group bootstrap gave AP-difference bounds [0.00139, 0.01368] and ROC-difference bounds [0.00143, 0.00450]. These conditional intervals do not account for prior epoch selection or repeated validation inspection. They support further investigation, not model promotion. Four simple checkpoint averaging recipes also failed to reach 95% cross-fitted sensitivity. The full audit is in `artifacts/sampling_diagnostics_20260908/ensemble_audit.json`; the earlier experiment remains failed under its original criteria.

## New evidence and intervention

The current training split contains 19,328 images, 12,527 lesions and 874 melanoma lesions. Within BCN20000, 1,709 melanoma photographs describe only 315 lesions. Some lesions have 27 photographs. The old within-stratum image sampler exposes a 27-photo lesion 27 times as often as a single-photo lesion in that source/diagnosis stratum. Evaluation is lesion-level. This is an exposure imbalance, not proof of the cause of poor generalization.

`--sampling-unit lesion` visits each lesion once per shuffled source/diagnosis cycle, selecting an original photograph uniformly on each visit. All photographs remain eligible. It does not delete files, change diagnoses, or move held-out images into training. The outer source/diagnosis probability and 45% positive sampling rate are unchanged. No hard-negative reweighting is combined with this experiment. The legacy `image` default is preserved. TensorFlow samples small row-index tables before decoding images; no image tensors are cached in RAM.

## Fixed comparison

- New root: `artifacts/sampling_recovery_20260908`.
- Seed 42 reuses the completed frozen-normalization image-sampling control and trains only the new lesion-sampling arm. All three archived control checkpoints, scores, labels, split groups, and relevant settings are verified before reuse. Reusing the control saves a redundant training run; it is disclosed in the results.
- Both arms start from the preserved original baseline, not from the selected experimental checkpoint. Both freeze normalization and use identical focal loss, auxiliary loss, resolution, batch size, optimizer settings, class/source balance and budgets: one head epoch, two fine-tune epochs, 1,000 batches each. These sampled intervals are not complete dataset passes.
- Evaluate all three candidate checkpoints on the same validation lesions, using batch 4, one view, masked metadata, a fixed .5 output-head blend and the original group-separated threshold folds. No test or external inference is scheduled.
- Keep the existing strict joint operating gate: measured sensitivity at least 95% and no worse than baseline; specificity gain at least one absolute percentage point; no AP/ROC decrease; no decrease on those metrics versus the matched control; positive conditional paired specificity-difference interval lower bounds versus both references.
- Only a passing first screen triggers fresh image/lesion control runs at seed 137. At most three new training runs. Passing both seeds would justify independent confirmation, not automatic replacement or clinical use. A failure stops expansion.

## Execution

From the project directory in WSL:

```bash
bash launch_sampling_recovery.sh
```

The detached driver holds the shared recovery lock, checks active training processes and disk space, fingerprints code and data, and checkpoints each epoch. Read `status.json`, `driver.log`, `lesion_seed42.log` and later `validation_seed42.log` inside the new root. The final decision is `validation_report.json`. Restarting the same launcher resumes the existing run; completed phases are verified and skipped. Do not edit fingerprinted code during a live run. Keep the computer plugged in and awake.

Changing sampler behavior is a hypothesis test, not a guarantee of higher accuracy. The remaining limits include few independent melanoma cases, unknown patient identities in some sources, acquisition differences, and reused development validation. No 95%-accuracy claim is made.

## Verification record

The Windows regression suite passed 82 tests, followed by one additional passing multi-stratum image/label alignment test (83 distinct tests in total). The WSL TensorFlow environment passed 12 targeted tests, including a real synthetic fit on the GTX 1650. The plan preparation verified original model and control hashes, unchanged train/validation/test identities and labels, and reproduction of archived operating metrics. The launcher passed shell syntax validation.

At startup on September 8, 2026, the detached driver PID was 399 and training child PID was 431. The child loaded the reference model and entered head epoch 1 of 1, with two subsequent fine-tune epochs planned. This is a historical startup record; consult `status.json` and the phase logs for current state. Software-test success is not a model-accuracy result.

The exact 13 fingerprinted source files were copied into `artifacts/sampling_recovery_20260908/code_snapshot/` and verified against the plan. The driver still checks the working source files before phase transitions, so do not modify them during the run. Windows AC idle sleep was verified as Never; battery idle sleep remains 600 seconds.
