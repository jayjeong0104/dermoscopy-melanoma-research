# Operating-point recovery study

## What changed and why

The completed hard-negative experiment remains a failed improvement attempt under its original criteria. Its reports and model files are not overwritten. The reference is still `artifacts/melanoma_v1/run_20260822_111527/best_model.keras`, SHA-256 `62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171`.

Two concrete weaknesses were found in the development workflow:

1. In the hard-negative seed-137 fine-tune, epoch 1 logged 73.09% specificity at 95.17% same-validation sensitivity. Epoch 2 increased average precision by only about 0.00021 while specificity fell to 71.88%. AP-only checkpointing overwrote epoch 1. This is evidence of conflicting objectives, not proof that the lost epoch would generalize better. Its weights cannot be recovered from a metrics log.
2. A threshold chosen and measured on the same validation labels does not independently demonstrate 95% sensitivity. The new CPU-only audit uses five fixed calibration/scoring folds, grouped by available patient IDs or lesion IDs when patient identity is unavailable. No group's scoring labels choose its own threshold.

Using a fixed 50/50 direct/diagnosis-head blend on the previous single-view predictions:

| Baseline metric | Threshold fitted on all validation | Group-cross-fitted threshold |
| --- | ---: | ---: |
| Sensitivity | 95.17% | 94.48% |
| Specificity | 72.45% | 72.40% |
| False negatives | 14 | 16 |
| False positives | 1,071 | 1,073 |

The CNN weights did not change. This difference measures threshold-estimation behavior, not hardware damage or a newly worse trained model. The underlying validation set has been inspected repeatedly, so even the cross-fitted result remains a development estimate. It is not independent clinical validation.

Audit artifacts: `artifacts/operating_policy_audit_20260907/operating_policy_audit.json` and the saved per-lesion cross-fitted decisions. The audit verifies model/cache hashes, ordered cache inputs, and reproduction of the original saved probabilities. None of the nine saved baseline/candidate checkpoints passed the newly declared joint operating-point screen in this retrospective audit. This audit does not relabel the previous study as successful.

## New training hypothesis

The EfficientNet backbone's normalization was already frozen, but the image and metadata head BatchNorm layers continued updating using batches of only four oversampled examples. Gradient accumulation does not combine those batches' BatchNorm statistics. The next hypothesis is that freezing these normalization layers during conservative warm-start fine-tuning will improve stability and generalization.

This is plausible, not established as the cause of the plateau. [Keras documents the difference between training-time batch statistics and inference-time moving statistics, and the effect of freezing BatchNorm](https://keras.io/api/layers/normalization_layers/batch_normalization/). The broader fine-tuning approach follows [TensorFlow's guide](https://www.tensorflow.org/tutorials/images/transfer_learning). Separating threshold tuning from scoring follows [scikit-learn's threshold-tuning guidance](https://scikit-learn.org/stable/modules/classification_threshold.html).

## Prespecified protocol

- Run root: `artifacts/operating_recovery_20260907`. Only one GPU child runs at a time under the shared recovery lock.
- Start both arms from the unchanged reference checkpoint and the same 19,328 training images. Verify unchanged train/validation/test identities, labels, and hash/group/lesion boundaries. Do not add validation examples to training, alter labels, download data, or delete source images.
- Seed 42 compares unchanged normalization against frozen BatchNorm. The only training intervention between arms is normalization freezing. Both use 300-pixel EfficientNetV2B1, batch 4, accumulation 2, focal loss, the previous source/diagnosis balance, 45% positive sampling, head LR 1e-5 and fine-tune LR 3e-6. No hard-negative reweighting is used.
- Each arm runs one head epoch plus two fine-tune epochs, with 1,000 batches per epoch. These are sampled training intervals, not complete passes over the dataset.
- Retain every epoch in its own `.keras` file. New checkpoint selection prioritizes cross-fitted specificity among candidates meeting the sensitivity constraint. If none meet it, it prioritizes recall, without claiming that the constraint was achieved. Historical AP metrics are still logged for comparison.
- Evaluate all three archived checkpoints per arm and the baseline using identical batch-4, single-view, masked-metadata inference and a fixed 50/50 output blend. No per-checkpoint blend search is used for the operating decision. Cache version 3 includes inference batch size and TensorFlow version to avoid reusing numerically different inference protocols.
- Freeze the five group-fold assignments before training. Cross-fitting recalibrates the decision threshold on four folds and scores the remaining fold. It does not retrain the CNN across five folds. Aggregate out-of-fold decisions to measure actual sensitivity, specificity, precision, and accuracy.
- A screening candidate needs cross-fitted sensitivity at least 95% and no lower than baseline, specificity at least one absolute percentage point above baseline, and no AP or ROC AUC decrease. It must not regress on those four metrics versus the matched control. Require positive lower bounds for paired split-group specificity-difference bootstrap intervals versus both references; these remain conditional development estimates, not independent significance tests.
- Only a passing seed-42 result schedules the same two-arm comparison with seed 137. Maximum four training runs. A failed screen stops the study rather than spending more hours on the same unproven intervention.
- Even if both seeds pass, do not automatically replace the reference, run test/external inference, or claim clinical readiness. A clean independent confirmation study is still required. This is a new specificity-first development objective, not retroactive relaxation of the previous AP-gain experiment.

## Execution and recovery

From WSL in the project directory:

```bash
bash launch_operating_recovery.sh
```

The detached driver records the current child PID, phase, and log path in `status.json`. Detailed logs are `control_seed42.log`, `frozen_bn_seed42.log`, and `validation_seed42.log`, with corresponding seed-137 files only if confirmation is triggered. Results are recorded in `seed42_validation_report.json`, optionally `seed137_validation_report.json`, and the final `validation_report.json`.

Use the same launcher after interruption. Completed phases are hash-checked and skipped; interrupted stages recover completed epochs. An incomplete epoch may repeat. Completed experiments do not restart. Do not edit fingerprinted training code or input files while a study is active. Keep the computer plugged in and awake; closing the conversation does not stop the detached driver, but sleep or shutdown prevents computation.

## Research scope

This is melanoma versus not melanoma, not all skin cancers versus healthy skin. A not-melanoma result can include other cancers. No 95%-accuracy guarantee is made. Label quality, missing patient IDs, limited positive-case diversity, dataset-specific differences, and adaptive reuse of validation remain limitations. Software tests verify execution and safeguards, not medical accuracy.

## Launch verification

On September 7, 2026, at approximately 11:28 AM EDT (15:28 UTC), the detached study driver was PID 403 and its sole training child was PID 435 in WSL Ubuntu-24.04. The active phase was `control_seed42`, head epoch 1 of 1, followed by two planned fine-tuning epochs. TensorFlow loaded the reference checkpoint, registered the GTX 1650, entered Keras training, and loaded cuDNN. A GPU snapshot recorded 33% utilization, 579 MiB total device memory use, and 41 C. This is a historical startup snapshot, not a live status or a measured accuracy improvement.

The full Windows regression suite passed 70 tests. Seventeen targeted WSL tests passed, including an actual two-epoch GPU fit verifying frozen BatchNorm statistics and per-epoch checkpoint retention. The later evaluator-contract test also passed in the full Windows suite. The baseline checkpoint hash remained unchanged and no source images were deleted. Windows AC idle sleep was verified as Never; battery idle sleep remains 600 seconds.

For current progress read `artifacts/operating_recovery_20260907/status.json` and the phase log it names. Driver output is `artifacts/operating_recovery_20260907/driver.log`; the initial training log is `artifacts/operating_recovery_20260907/control_seed42.log`. Performance results are pending until the validation report is produced. Do not infer improvement from successful software tests or GPU activity.
