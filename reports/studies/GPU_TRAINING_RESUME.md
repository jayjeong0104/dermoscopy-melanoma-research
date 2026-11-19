# GPU Training Resume

Saved: 2026-08-17 (America/New_York)

## Active Improved GPU Run

- Resumed: 2026-08-17 18:19:07 EDT.
- Launcher PID: `389`; TensorFlow child PID at launch: `396`.
- Run directory: `artifacts/multitask_v2/run_20260817_182119`.
- Log: `artifacts/multitask_v2/gpu_training_20260817_181907.log`.
- Status file: `artifacts/multitask_v2/gpu_training_20260817_181907.exit`.
- Configuration: EfficientNetV2-B1, 300 px, physical batch 4, two-step gradient accumulation (effective batch 8), one data worker, one prefetched batch, focal loss, and 50% auxiliary metadata modality dropout.
- Warm start: every compatible v2 layer restored from `artifacts/multitask_v2/run_20260817_093453/best_head_model.keras`.
- Verified: head epoch 1 completed in 854 seconds with validation accuracy `80.14%`, ROC-AUC `0.8836`, and PR-AUC `0.8299`; host RSS was `2233.7 MiB` after cleanup. Head epoch 2 is in progress, followed by up to 12 fine-tuning epochs.

## Queued Melanoma Run

- Queue PID: `1240`.
- Queue log: `artifacts/melanoma_v1/queued_training_20260817_191443.log`.
- Status file: `artifacts/melanoma_v1/queued_training_20260817_191443.exit`.
- Windows keep-awake PID: `12948`; it watches the queue PID file for up to 12 hours. The display may turn off, but automatic system sleep is suppressed while the queue remains active.
- The queue waits for PID `389`; it does not overlap GPU training.
- It then runs helper tests and starts a lesion-safe fold-0 melanoma evaluation with fold 1 for validation, a reset binary head, controlled 45% positive sampling, a validation-only 95% recall constraint, lesion-level metrics, 95% confidence intervals, and 8-view test-time augmentation.
- The official 1.27 GiB DERM12345 patient-level test archive downloaded to `D:\SkinCancerData\DERM12345\derm12345_test.zip`; its size is `1364209784` and verified MD5 is `eaf822e5a3951875b7466047426b2358`.
- The two official DERM12345 training archives (4.84 GiB total) also downloaded and passed their published MD5 checks. Queue PID `1240` will extract 9,860 training images and 2,485 locked test images after the current run exits, exact-deduplicate the training manifest, generate patient-grouped folds, train on HAM10000 + BCN20000 + DERM12345-train, and then evaluate DERM12345-test and PH2 automatically.
- Metadata audit found three published train/test patient-ID overlaps (`DFSP`, `MPD`, and `SA`), covering 21 train rows and four test rows. The preparation script excludes all 21 overlapping training images, and the external evaluator rejects both patient-ID and exact-hash overlap.

Monitor from PowerShell:

```powershell
Get-Content -Wait "artifacts\multitask_v2\gpu_training_20260817_181907.log"
nvidia-smi
```

Do not launch a second job while `artifacts/multitask_v2/active_training.pid` exists and its WSL process is alive.

## Failed V2 Attempt Preserved

- `artifacts/multitask_v2/run_20260817_093453` reached a best validation PR-AUC of `0.8239` at head epoch 3.
- It stopped during epoch 4 because WSL exhausted its 3.8 GiB host-memory allocation while reading images; this was not a GPU OOM.
- The valid `best_head_model.keras` checkpoint is the warm start for the active low-memory run.

## Completed Full GPU Run

- Finished: 2026-08-16 22:01:52 EDT with exit code `0`.
- Run directory: `artifacts/multitask/run_20260816_191728`
- Log: `artifacts/multitask/gpu_training_20260816_191520.log`
- Selected model: `best_finetune_model.keras`
- Internal binary test set: 3,325 images.
- Internal accuracy: `80.84%`; balanced accuracy: `81.14%`.
- High-risk precision: `72.26%`; recall: `82.47%`; F1: `77.03%`.
- ROC-AUC: `0.8919`; PR-AUC: `0.8386`.
- Eight-class diagnosis accuracy: `67.46%`.
- PH2 external set: 200 images, including 40 melanomas.
- PH2 ROC-AUC: `0.8449`, but the fixed operating threshold predicted every image as benign, producing `0%` melanoma recall.

The PH2 result demonstrates severe cross-dataset calibration/domain shift. Its apparent `80%` accuracy is the benign-class prevalence and must not be reported as successful melanoma detection.

## Completed

- Rebuilt the HAM10000 + BCN20000 manifest without deleting source images.
- Clean dataset: 22,377 images from 11,043 lesions.
- Removed only 47 verified byte-identical, same-label copies and 4 images from 2 exact-hash label-conflict groups.
- Retained 410 perceptual-similarity candidates because they were not proven exact copies.
- Manifest: `data/combined_ham_bcn/combined_manifest.csv`
- Manifest SHA-256: `3CCB5530C96517B21D43D3A33242D5A35AFEA615E8CB95CC7670D7AA411BC592`
- Added and smoke-tested `train_multitask.py` with EfficientNetV2, image + patient metadata, diagnosis auxiliary learning, source/diagnosis-balanced sampling, validation calibration, and recall-constrained threshold selection.
- Added and smoke-tested `evaluate_multitask_ph2.py` for external PH2 evaluation.
- NVIDIA Windows driver 610.47 is installed and active on the GeForce GTX 1650 4 GB.
- Ubuntu 24.04 LTS is installed under WSL2.
- TensorFlow 2.21 and its CUDA runtime are installed at `/mnt/d/SkinCancerData/venvs/skin-cancer-tf`.
- TensorFlow GPU detection was verified with `run_wsl_python.sh`.

## Resume After Reboot

1. Verify WSL and the Windows driver:

   ```powershell
   wsl --status
   wsl -l -v
   nvidia-smi
   ```

2. Finish or install Ubuntu if it is not listed, then update WSL:

   ```powershell
   wsl --update
   wsl --install -d Ubuntu
   ```

3. From Ubuntu, run the prepared environment setup:

   ```bash
   cd "/path/to/dermoscopy-melanoma-research"
   bash setup_wsl_gpu.sh
   ```

4. Verify TensorFlow reports at least one GPU. Then run a short GPU smoke test before the full job.

5. Launch the full accuracy-focused run from the project directory:

   ```bash
   bash launch_gpu_training.sh
   ```

If the 4 GB GPU runs out of memory, retry with `--batch-size 4`. PH2 is excluded from training and calibration, but prior PH2 results have now informed architecture development.

## Baseline To Beat

Completed transfer-learning run: `artifacts/transfer_learning/run_20260816_103515`

- Test accuracy: 81.93%
- ROC AUC: 0.8985
- Precision: 75.09%
- Recall: 81.76%
- HAM recall: 54.9%
- BCN recall: 89.4%

Do not claim improvement until the full run is complete and the held-out internal test set has been evaluated. Treat PH2 as a development external set and obtain another independent external set for a final unbiased estimate.
