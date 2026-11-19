# Fixed budget-extension study results

The fixed budget extension was rejected at inner model selection. No new calibration or scored inference was run for the pilot.

The objective remains fewer false positives with at least 95% melanoma sensitivity. These are development experiments, not independent clinical confirmation. The published model is unchanged.

Completed 2026-11-06T13:57:55-05:00 (America/New_York). Frozen plan (`artifacts/budget_extension_20261106/experiment_plan.json`); Study decision (`artifacts/budget_extension_20261106/study_result.json`).

## Predeclared trigger and hypothesis

This is the single fixed fallback in a program declared before the source-independence candidate's calibration/scored outcomes. It activates only if that first pilot fails. The source-independence and budget trials remain separate comparisons; their outcomes are not pooled, and the fallback does not use source-independence weights.

Hypothesis, not established cause: Additional optimization on the same fitting distribution may improve high-sensitivity discrimination. Original control training binary loss fell and selection AP rose through the last budget epoch; these are suggestive training-only observations, not proof of undertraining.

The original short control's falling training loss and rising selection AP motivated testing additional optimization. Those observations do not prove undertraining. The program permits this one extended budget and conditional matched repeats, with at most six new training runs across both studies. It does not authorize another budget, threshold or architecture search.

Frozen two-study program (`artifacts/improvement_program_20261106.json`); Fallback activation (`artifacts/budget_extension_20261106/fallback_activation.json`); Separate source-independence pilot results (`artifacts/source_independence_20261106/seed_42/report.json`).

## Controlled training change

Both arms start from fresh ImageNet initialization with the original control's source/class weights, 25% melanoma mass, and unchanged patient→lesion→photo conditional sampling. Architecture, losses, preprocessing and metadata policy remain fixed. The extended arm is a fresh training run, not a continuation from a selected checkpoint.

The extended schedule preserves the original two head epochs (8,000 draws) and first four fine-tuning epochs (16,000 draws) exactly. It appends 32,000 fixed fine-tuning draws using the original fine seed plus 1,000,003, yielding two head plus twelve fine epochs and 56,000 total draws. Prefix and append source/class quotas are rounded separately; the combined fine stage is not rerounded.

Both recipes use 1,000 microbatches per epoch, physical batch four and accumulation four. The short control has 24,000 draws and 1,500 nominal optimizer updates; the extended arm has 56,000 draws and 3,500 nominal updates. Actual consumed batches and mixed-precision skipped updates are reported below.

ReduceLROnPlateau retains the fixed original rule: monitor inner specificity, patience one head/two fine, factor 0.4, minimum learning rate 1e-7. Early-stopping patience cannot truncate the bounded run. More epochs can cause more applications of this same rule. Exact draw prefixes, initialization and scheduler policy do not guarantee bitwise-identical GPU optimization trajectories.

The seed-42 short control is the verified November 4 run and cached predictions, whose outcomes were already known. It is not contemporaneously retrained. Later authorized seeds have fresh matched short controls. Historical development selection remains a limitation despite the preserved comparison recipe.

## Inner gate and stopping decisions

A candidate proceeds to separate calibration/scoring only if its selected checkpoint has strictly higher inner-selection specificity at 95% sensitivity than the matched short control AND is a fine-tuning checkpoint after epoch four. An inner-rejected pair has no new outer predictions or predictive-performance claim. The longer run offers more checkpoint-selection opportunities; passing this gate is not independent confirmation.

| Seed | Control inner specificity | Candidate inner specificity | Selected stage | Selected epoch | Inner gate | New outer evaluation |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.6498 | 0.6498 | finetune | 3 | reject | not performed |

Completed training-pair seeds: 42. Unscored seeds: 42. Unattempted conditional seeds: 137, 314.

Only a pilot passing every original outer acceptance gate authorizes seeds 137 and 314. Both repeat training pairs must then finish, even if one fails its inner gate. An unscored repeat prevents robust acceptance.

Saved decision: Pilot failed the preregistered training-only inner-selection gate; no new calibration/scoring or repeat training was run.

### Seed 42: outer evaluation omitted

No candidate scoring sensitivity, specificity, precision, accuracy, balanced accuracy, PR-AUC/AP, ROC-AUC, confusion matrix or bootstrap interval is available for this pair. These quantities are not estimated from inner selection scores or borrowed from another candidate.

## Evaluation policy and interpretation

The original fit/selection/calibration/scoring partitions remain fixed. For evaluated pairs, thresholds are fitted only on separate calibration groups at 97.5% empirical melanoma sensitivity and frozen before every fresh scored inference. The cached pilot control retains its original threshold and earlier score cache; no newly blinded control inference is claimed. New candidate checkpoints are selected using inner model selection only, and scored labels never choose their thresholds.

Scored acceptance requires at least 95% melanoma sensitivity, at least 20% fewer false positives versus both matched short control and natural reference, no additional total melanoma misses, and higher overall and balanced accuracy. Every source may lose at most 3 percentage points of sensitivity and at most one detection, with at most a 3-point specificity loss. These rules were not relaxed after a failed inner or outer result.

No outer bootstrap was run because every attempted pair stopped at inner selection. The planned 2,000-replicate bootstrap applies only to pairs that actually undergo outer evaluation; no uncertainty interval is invented for an unscored model.

## Every attempted stage and epoch

| Seed | Arm | Stage candidate | Best epoch | Inner specificity at 95% | Decision | SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | Short matched control (cached Nov 4) | head | 2 | 0.6193 | not selected by fixed inner criterion | de1ae8b4c9f96fceca21e13073b35a4e1af2eb527511c34cd33363d4200cd4c9 |
| 42 | Short matched control (cached Nov 4) | finetune | 3 | 0.6498 | selected | 4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f |
| 42 | Extended budget | head | 2 | 0.6193 | not selected by fixed inner criterion | 1298106a9980feb216ae4ece56f7d5611b7757255023a1121f32740dfef98a1d |
| 42 | Extended budget | finetune | 3 | 0.6498 | selected | 1c2ee544ef85d1897ad2c0b84fe74c8ea390cf443f0b49efe18667bd5624dcd6 |

| Seed | Arm | Stage | Epoch | Inner specificity at 95% | Inner AP | Inner ROC AUC | Learning rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Short matched control (cached Nov 4) | head | 1 | 0.5810 | 0.4005 | 0.8695 | 0.00030000001 |
| 42 | Short matched control (cached Nov 4) | head | 2 | 0.6193 | 0.4448 | 0.8843 | 0.00030000001 |
| 42 | Short matched control (cached Nov 4) | finetune | 1 | 0.6341 | 0.4611 | 0.8862 | 9.9999997e-06 |
| 42 | Short matched control (cached Nov 4) | finetune | 2 | 0.6442 | 0.4562 | 0.8885 | 9.9999997e-06 |
| 42 | Short matched control (cached Nov 4) | finetune | 3 | 0.6498 | 0.4726 | 0.8916 | 9.9999997e-06 |
| 42 | Short matched control (cached Nov 4) | finetune | 4 | 0.6115 | 0.4762 | 0.8868 | 9.9999997e-06 |
| 42 | Extended budget | head | 1 | 0.5810 | 0.4005 | 0.8695 | 0.00030000001 |
| 42 | Extended budget | head | 2 | 0.6193 | 0.4449 | 0.8843 | 0.00030000001 |
| 42 | Extended budget | finetune | 1 | 0.6341 | 0.4611 | 0.8861 | 9.9999997e-06 |
| 42 | Extended budget | finetune | 2 | 0.6442 | 0.4562 | 0.8885 | 9.9999997e-06 |
| 42 | Extended budget | finetune | 3 | 0.6498 | 0.4726 | 0.8916 | 9.9999997e-06 |
| 42 | Extended budget | finetune | 4 | 0.6115 | 0.4764 | 0.8868 | 9.9999997e-06 |
| 42 | Extended budget | finetune | 5 | 0.6032 | 0.4845 | 0.8904 | 9.9999997e-06 |
| 42 | Extended budget | finetune | 6 | 0.6241 | 0.4888 | 0.8912 | 4e-06 |
| 42 | Extended budget | finetune | 7 | 0.6289 | 0.4911 | 0.8943 | 4e-06 |
| 42 | Extended budget | finetune | 8 | 0.6272 | 0.4912 | 0.8945 | 1.6e-06 |
| 42 | Extended budget | finetune | 9 | 0.6324 | 0.4931 | 0.8951 | 1.6e-06 |
| 42 | Extended budget | finetune | 10 | 0.6311 | 0.4936 | 0.8953 | 6.4e-07 |
| 42 | Extended budget | finetune | 11 | 0.6272 | 0.4941 | 0.8953 | 6.4e-07 |
| 42 | Extended budget | finetune | 12 | 0.6267 | 0.4941 | 0.8953 | 2.5599999e-07 |

## Actual budget, scheduler and runtime

| Seed | Arm | Stage | Epochs | Microbatches | Applied updates | Skipped updates | Image draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Short matched control (cached Nov 4) | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Short matched control (cached Nov 4) | finetune | 4 | 4000 | 999 | 1 | 16000 |
| 42 | Extended budget | head | 2 | 2000 | 500 | 0 | 8000 |
| 42 | Extended budget | finetune | 12 | 12000 | 2998 | 2 | 48000 |

| Seed | Arm | Stage | LR patience | Factor | Minimum LR | Early-stop patience | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Short matched control (cached Nov 4) | both | head 1; fine 2 | 0.4 | 1e-7 | head 3; fine 5 | historical frozen trainer rule; no new callback file |
| 42 | Extended budget | head | 1 | 0.4 | 1e-07 | 3 | saved callback policy |
| 42 | Extended budget | finetune | 2 | 0.4 | 1e-07 | 12 | saved callback policy |

| Seed | Arm | Phase | Attempt | Started Eastern | Finished Eastern | Recorded minutes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | Short matched control (cached Nov 4) | training | 1 | 2026-11-04T17:15:32-05:00 | 2026-11-04T17:43:03-05:00 | 28.09 | complete |
| 42 | Extended budget | training | 1 | 2026-11-06T12:59:05-05:00 | 2026-11-06T13:57:51-05:00 | 61.03 | complete |

This fallback executed 1 new training runs. Newly executed recorded phase time totals 61.03 minutes; historical control time is excluded. Recorded elapsed times and wall-clock timestamps are preserved as saved, without forcing agreement. The sum excludes orchestration/verification and unrecorded interruption gaps.

| Seed | Arm | Source | Melanoma target | Consumed draws |
| --- | --- | --- | --- | --- |
| 42 | Short matched control (cached Nov 4) | BCN20000 | 0 | 5048 |
| 42 | Short matched control (cached Nov 4) | DERM12345 | 0 | 1588 |
| 42 | Short matched control (cached Nov 4) | HAM10000 | 0 | 11364 |
| 42 | Short matched control (cached Nov 4) | BCN20000 | 1 | 2602 |
| 42 | Short matched control (cached Nov 4) | DERM12345 | 1 | 362 |
| 42 | Short matched control (cached Nov 4) | HAM10000 | 1 | 3036 |
| 42 | Extended budget | BCN20000 | 0 | 11779 |
| 42 | Extended budget | DERM12345 | 0 | 3706 |
| 42 | Extended budget | HAM10000 | 0 | 26515 |
| 42 | Extended budget | BCN20000 | 1 | 6072 |
| 42 | Extended budget | DERM12345 | 1 | 844 |
| 42 | Extended budget | HAM10000 | 1 | 7084 |

## Limits on causal and clinical conclusions

The clean natural reference (c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f) used 77,312 historical microbatches and checkpoint selection on reused original validation data. It is a development performance target, not a matched budget-control experiment. Differences from it also reflect sampling, fitting/selection cohorts and training duration. The archived v0.1 checkpoint 62c7603e41ee4d30f43f6b4cb2c129cedb3fe16efd8cd1a9fae9fef967538171 has historically exposed ancestry and is not used for initialization or substituted as the clean reference.

Known patients and recorded lesions remain grouped wherever identities permit. HAM/BCN patient identities are incomplete and DERM lesion IDs are image proxies. No genuinely eligible untouched independent confirmation cohort was established. Test/HIBA and protected external images were not evaluated; a new split of inspected data would not be fresh confirmation.

The bounded result rejects this fixed extension before outer evaluation. It does not estimate whether the unscored candidate would reduce clinical false alarms, prove that all longer training is ineffective, or establish a technological limit. The unresolved bottleneck remains high-sensitivity discrimination across sources.

## Verification and artifacts

Independent verification passed 1246 checks across 525 hashed artifacts and 7 completion markers. The renderer rechecks critical inputs against the verifier's saved hashes. Independent verification (`artifacts/budget_extension_20261106/final_verification.json`).

| Software check | Tests | Passed | Log |
| --- | --- | --- | --- |
| Pinned WSL prefix, scheduler, trigger, selection, evaluation and reporting guards | 43 | True | Log (`artifacts/budget_extension_20261106/software_checks.log`) |

Overlapping software suites are not additive unique tests or predictive-performance evidence.

Study completion (`artifacts/budget_extension_20261106/study_complete.json`); Report provenance (`artifacts/budget_extension_20261106/report_provenance.json`).

Seed 42, Short matched control (cached Nov 4): Selection (`artifacts/training_error_study_20261104/seed_42/control/selection.json`); Selected checkpoint (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/best_finetune_model.keras`); Configuration (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/run_config.json`); Resumable run (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801`); Consumed exposure (`artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801/sampling_exposure_consumed.json`).

Seed 42, Extended budget: Selection (`artifacts/budget_extension_20261106/seed_42/candidate/selection.json`); Selected checkpoint (`artifacts/budget_extension_20261106/seed_42/candidate/training/run_20261106_130123/best_finetune_model.keras`); Configuration (`artifacts/budget_extension_20261106/seed_42/candidate/training/run_20261106_130123/run_config.json`); Resumable run (`artifacts/budget_extension_20261106/seed_42/candidate/training/run_20261106_130123`); Consumed exposure (`artifacts/budget_extension_20261106/seed_42/candidate/training/run_20261106_130123/sampling_exposure_consumed.json`).
