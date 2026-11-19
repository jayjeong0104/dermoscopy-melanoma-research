# Frozen-Representation Study

## Completed Result (October 1, 2026)

Both arms and both seeds completed after the I/O repair. The decision in
`artifacts/foundation_recovery_20260909/validation_report.json` is
`retain_baseline`. PanDerm precision was 18.53% and 18.18%; the incumbent-feature
control achieved 19.28% and 19.87%. None passed the joint sensitivity/precision
screen against the retained reference (20.40% precision, 94.83% sensitivity).
The archived completion manifest and 248 output hashes were verified.

The subsequent numerical audit found incomplete optimization of these linear
heads, not a demonstrated GPU or task ceiling. See `CONVERGENCE_RECOVERY.md`
for the completed convergence-checked fusion study and current full-frame
follow-up. This original protocol and its failed promotion decision are retained
unchanged; do not relaunch it as a new experiment.

## Purpose

The earlier short warm-start experiments did not establish a hardware or task
ceiling. This study changes pretrained visual features instead of repeating a
sampling or normalization adjustment. It is a development experiment, not a
promise of improvement.

- Retained model: `artifacts/melanoma_v1/run_20260822_111527/best_model.keras`.
- New study: `artifacts/foundation_recovery_20260909`.
- Control: frozen trained EfficientNetV2B1 backbone, before its existing head.
- Candidate: frozen PanDerm-Base ViT-B/16 encoder.
- Same TensorFlow standardized, L2-regularized logistic head procedure on both.
- Every original training photograph contributes to a mean lesion embedding.
- Target remains melanoma versus non-melanoma, not all skin cancers versus benign.

## Protocol

The original train, validation, and test identities remain unchanged. Test CSV
metadata is read only for overlap checks; no test image is opened or scored.
The training split has 19,328 images and 12,527 lesions, including 874 melanomas.
The validation split has 6,443 images and 4,177 lesions, including 290 melanomas.

Head selection uses a fixed, grouped 80/20 subdivision of the original training
lesions. Feature standardization is fit only on each head's training portion.
Three predeclared L2 values (0.0001, 0.001, 0.01) are evaluated for up to 200 full
head-training epochs, with a minimum training budget of 40 epochs and patience
of 30. Select the epoch and L2 setting by inner specificity at fitted 95%
sensitivity, with average precision as tie-breaker. Refit that head configuration
on all training lesions using both seeds 42 and 137 before outer validation.
Seed repetitions test classifier fitting stability, not encoder fine-tuning variance.

Outer validation uses the same five group-separated threshold-calibration folds
as the retained reference. Report recall, specificity, precision, accuracy, AP,
ROC AUC, confusion counts, source performance, and conditional paired uncertainty.
Both seeds must pass the existing high-sensitivity improvement screen and the
matched-probe guards to be called promising. No checkpoint is promoted automatically.
Normalization, classifier fitting, and hyperparameter choice do not use outer
validation features or labels. Outer validation remains repeatedly used development
data and is not independent confirmation.

The incumbent encoder already saw all original training images, including this
new inner head-selection holdout. Its inner results are therefore not an unbiased
encoder evaluation. Only the fixed outer validation comparison is used to compare
encoders. Architecture, pretraining and official image preprocessing differ between
arms: this compares usable representation recipes, not an isolated causal ablation.

## PanDerm Provenance

Official source: https://github.com/SiyuanYan1/PanDerm

Paper: https://www.nature.com/articles/s41591-025-03747-y

Pinned revision: `fd7a80748ba7fc3e203fed88f909f4689d0d6f24`.

Base checkpoint: https://drive.google.com/file/d/17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB/view

Downloaded size: 343,298,382 bytes. Locally recorded SHA256:
`be1e0fb108b3bc58721cb5195f136c948160799438f222acf1fd142230ac1ff1`.
This is an integrity record of the official download, not an independently
published author checksum.

The official encoder source is stored unchanged in
`artifacts/pretrained/panderm_base/modeling_finetune.py`, with SHA256
`63fbb03283bb5d61ebd24e4790b66f3495996cc37f000f7003eec0a277bd1ab1`.
Attribution: Siyuan Yan and colleagues, PanDerm (Nature Medicine, 2025).
The repository states CC-BY-NC-ND 4.0, non-commercial academic research use;
do not assume that distributing adapted checkpoints is permitted.

The Base release is smaller than the Large model evaluated in the main paper;
paper results must not be claimed as this candidate's results. Private pretraining
identities cannot be fully audited for overlap with our cohorts. The authors
describe curated pretraining to limit benchmark overlap, but this is not proof
of independence for our particular checkpoint and splits. A passing development
screen still needs an independently sourced, overlap-audited confirmation cohort.

## Runtime and Recovery

PyTorch is used only for the frozen official encoder. TensorFlow trains the
classifier; the original TensorFlow environment is not upgraded. This produces
a two-stage research pipeline, not a new end-to-end TensorFlow image model.

- Separate encoder environment: `/mnt/d/SkinCancerData/venvs/skin-cancer-features`.
- Setup: `bash setup_feature_encoder.sh` (pinned Torch 2.7.1/cu118).
- Encoder inference: batch 4, one official center-cropped 224-pixel view, FP16 autocast.
- Control inference: batch 4, existing 300-pixel resize, TensorFlow mixed precision.
- Completed feature chunks: 256 images, float32 embeddings, checksummed and atomically saved.
- Raw image SHA256 is checked as each image is read. No images are discarded or relabeled.
- Model/code/data/runtime fingerprints prevent incompatible cache reuse.
- Separate subprocesses prevent TensorFlow and PyTorch from holding GPU memory together.
- The shared kernel training lock prevents duplicate jobs from the recovery launchers.
- A completed experiment will not start again. An interrupted extraction resumes from
  verified chunks. Only an unfinished small head fit restarts, deterministically.

Start or resume from WSL, in the project directory:

```bash
bash launch_foundation_experiment.sh
```

Progress: `artifacts/foundation_recovery_20260909/status.json`, `driver.log`,
`extract_panderm_base.log`, `train_panderm_base.log`, and matching incumbent logs.
Final comparison: `validation_report.json`. Do not confuse synthetic smoke-test
results or inner training-selection scores with outer validation performance.

### File-Saving Repair

The September 30 run completed PanDerm extraction, then failed at a history JSON
replacement during the second classifier configuration. The operating system
returned `PermissionError` from `os.replace` in the OneDrive-backed directory.
The log does not identify the locking process. The file was not read-only and
its ACL allowed modification when investigated; this was not a GPU-memory error.

`artifact_io.py` now writes to unique same-directory temporary files, flushes
them to disk, and retries access/sharing/busy replacement errors for up to 60
seconds. It never deletes the previous artifact to force a replacement. A
persistent failure preserves the complete pending artifact and reports the
error; disk-full and unrelated errors are not retried. JSON, NPZ feature chunks,
classifier checkpoints, and classifier CSV outputs use this publication path.
If initial child-status publication fails, the driver terminates that child
instead of leaving untracked training running.

This is an I/O-only recovery, not a new scientific protocol. The original
`experiment_plan.json`, `code_snapshot`, input hashes, and completed feature
chunks remain unchanged. `io_repair.json` records explicit before/after source
hashes and the added helper. `io_repair_snapshot` preserves the repaired source
and original failure logs. Verification still rejects unrelated code, input,
or completed-output changes. The launcher is unchanged.

The recovery reuses completed extraction and completed classifier choices.
Only the unfinished small classifier fit restarts deterministically. Future
code changes still require a reviewed integrity update; do not remove hashes
or bypass verification to force a resume. The bounded retry handles transient
locks, not arbitrary power loss or permanently denied filesystem access.

Validation of this repair: the full Windows regression suite passed 112 tests;
30 targeted tests passed through WSL with temporary files on the actual project
filesystem, including 200 repeated progress-file replacements. The TensorFlow
GPU smoke test saved and reloaded a classifier with matching predictions.
The resumed real run subsequently completed both PanDerm classifier seeds and
advanced to the incumbent comparison, passing the previously failed stage.

## Error Review

`error_audit.json` inventories the retained reference's mistakes by source and
diagnosis; `expert_review_queue.csv` lists the actual lesion identities and image
paths for human review. It is not a completed dermatologist review. No suspected
label is changed, no difficult example is removed, and no held-out image is moved
into training. Source differences can reflect clinical case mix as well as image
acquisition; the inventory alone does not identify a causal explanation.
