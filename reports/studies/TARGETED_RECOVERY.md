# Targeted melanoma recovery

## Completed outcome

This experiment completed on 2026-09-07 at 06:02:56 UTC. Neither seed passed the original development gate. Selected hard-negative checkpoints produced 1,104 and 1,111 false positives versus the baseline's 1,071 at 95.17% same-validation sensitivity. The baseline was retained. `OPERATING_RECOVERY.md` documents the subsequent threshold/selection audit and a distinct new normalization study; the original failed result is not reclassified as a success.

## Scope and hypothesis

This remains a dermatoscopic **melanoma vs not melanoma** research model. Not-melanoma is not equivalent to benign or healthy. No clinical-use claim or guaranteed 95% accuracy is made.

The completed SIIM pilot did not beat the preserved reference at the required sensitivity. It should not be restarted. The next hypothesis is that modest, source-balanced exposure to difficult training negatives can reduce false alarms. This is an experiment, not an established improvement.

The reference remains `artifacts/melanoma_v1/run_20260822_111527/best_model.keras`, SHA-256 `62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171`.

## Implemented changes

- `--checkpoint-metric lesion_pr_auc` computes full validation, aggregates multiple images of each lesion, and selects the same direct/diagnosis probability blend used in checkpoint evaluation. Checkpointing, early stopping, and learning-rate reduction now see lesion average precision rather than the old image-level direct-head metric. Sensitivity, specificity, precision, and threshold are logged each epoch.
- `--tta-scheme d4_v2` implements eight distinct dihedral views. The old eighth view duplicated a rotation. Legacy defaults are retained for old configurations and calibration files. Historical artifacts are not recalculated or overwritten. New eight-view comparisons must evaluate and recalibrate the baseline and candidates under the same corrected scheme.
- Prediction caches now include ordered image identities, image hashes, runtime paths, metadata schema, and the TTA scheme. Incompatible caches are rejected.
- Training-only mining ranks negative lesions separately within each source/diagnosis stratum. At most 20% of its negative lesions receive weight 2; all other images have weight 1. Unknown diagnoses are not mined. This changes within-stratum exposure, not class/source mass. Positive sampling remains 45%. Labels are never changed and no image files are deleted.
- Resume checks include sampling-file hashes and checkpoint-selection settings. The new driver checks code/data fingerprints, shares the existing recovery lock, verifies completed-phase outputs, and refuses silent CPU fallback.
- Platform-specific memory trimming no longer raises a Windows `ctypes.CDLL(None)` error after an epoch.

## Bounded experiment

Actual run root: `artifacts/targeted_recovery_20260907_v1`. The similarly named directory without `_v1` contains an earlier prepare-only plan, not a training run.

1. Score the incumbent's 19,328 training images on the GPU, with one view and a fixed 0.35 direct-head blend. Verify exact identity/label coverage and absence of training/holdout hash, lesion, or split-group overlap. Record the mining report and sampling weights.
2. Compare unchanged sampling against capped hard-negative sampling for seeds 42 and 137. Each of the four runs starts from the same preserved checkpoint and uses one head epoch plus two fine-tuning epochs, 1,000 batches per epoch, batch size 4 and gradient accumulation 2. These are sampled fixed-budget epochs, not full passes over all training images.
3. Keep the previous focal loss, auxiliary diagnosis weight, augmentation, 300-pixel EfficientNetV2B1, source balancing, and conservative learning rates (head 1e-5, fine-tune 3e-6). Only the hard-negative policy differs within each seed pair. All four runs use lesion-based checkpoint selection.
4. Evaluate the baseline and both stage checkpoints per arm on the same 4,177 validation lesions. Select each arm's checkpoint by lesion average precision, then ROC AUC. Record source/diagnosis errors and 1,000 paired split-group bootstrap resamples for selected checkpoints.
5. Require hard-negative average precision and specificity at at-least-95% sensitivity to improve by at least 0.005 over the baseline, without lower ROC AUC, in **both** seeds. Require no regression against the corresponding control on those metrics. Only then run corrected eight-view validation confirmation on the baseline and both selected hard-negative checkpoints.

There is no automatic promotion, test inference, new dataset download, or expansion into long training. The expected workload is a few hours on the GTX 1650; optional eight-view validation adds time. Read actual logs for measured timing rather than treating this as a deadline.

## Start or resume

The driver was launched on 2026-09-07 at approximately 03:16 UTC (September 6, 23:16 EDT). Consult the live status file for the current phase; launch does not imply that training or validation has completed.

From WSL in the project directory:

```bash
bash launch_targeted_recovery.sh
```

The detached driver survives a closed conversation. It cannot execute while the computer is asleep or powered off. Use the same launcher to resume an interrupted experiment; do not start a fresh run or edit fingerprinted training code while it is active. Completed phases are checked and skipped. A completed experiment does not restart.

Recovery uses completed-epoch checkpoints. An incomplete epoch may be repeated; this is not a claim of bit-exact mid-batch resumption. Windows AC idle sleep was verified as disabled at launch; DC idle sleep remains 600 seconds, so keep the computer plugged in.

Read `status.json` and `driver.log` under the run root. Initial scoring logs to `mining.log`; subsequent phases use `control_seed42.log`, `hard_negative_seed42.log`, `control_seed137.log`, `hard_negative_seed137.log`, and `validation.log`. At completion, inspect `validation_report.json` for the gate result, not just raw accuracy.

## Evidence limits

The mining model already saw these training images. Its scores are an in-sample difficulty proxy, not independently adjudicated labels. Two seeds do not create independent patient cohorts, and bootstrap intervals are conditional on validation-selected checkpoints, blends, and thresholds. Existing validation and external development results have been repeatedly inspected. A genuinely independent confirmation set and expert review are still needed for generalization claims. Do not rotate held-out folds while warm-starting a checkpoint trained on the newly held-out patients; use a clean, unexposed initialization for that study.

Low-rate fine-tuning follows the [TensorFlow transfer-learning guide](https://www.tensorflow.org/tutorials/images/transfer_learning). Dataset acquisition bias is a plausible concern supported by [skin-lesion dataset bias research](https://arxiv.org/abs/1904.08818), but the observed source differences here do not establish their cause. More images alone are not the selected intervention because the controlled SIIM pilot did not demonstrate benefit.

## Engineering verification

Before launch, 52 Windows unit/integration tests passed, including a real synthetic Keras fit, lesion-metric checkpoint save, and CSV logging. Thirteen targeted tests also passed inside the WSL TensorFlow environment, followed by a separate real GPU fit/checkpoint smoke test on the GTX 1650. These synthetic test scores are not medical-model performance results. Python compilation and Bash launcher syntax checks passed. The incumbent model hash was verified unchanged, and the final experiment plan passed exact training/holdout identity checks.
