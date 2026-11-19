"""Run the preregistered, bounded SIIM/control comparison on local compute only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from artifact_io import save_csv
from checkpoint_lesion_scores import load_checkpoint_scores
from compare_model_runs import file_hash
from controlled_sampling import derive_base_source_weights, make_policy, with_added_source
from development_evaluation import fit_recall_threshold
from evaluate_siim_diversity_gpu import verify_completed as verify_inference_completed
from foundation_common import KEYS, ROOT, fingerprint, lesion_metadata, save_json
from siim_diversity_evaluation import ARMS, evaluate_siim_study, summarize_repeats

OUTPUT = ROOT / "artifacts/siim_diversity_20261104"
NATURAL = ROOT / "artifacts/natural_lesion_20261006/training/run_20261006_174318"
NATURAL_FEATURES = ROOT / "artifacts/progress_review_20261007/natural_features"
SEEDS = (42, 137, 314)
CODE = ("run_siim_diversity_study.py", "evaluate_siim_diversity_gpu.py",
        "siim_diversity_evaluation.py", "development_evaluation.py", "controlled_sampling.py",
        "train_multitask.py", "training_provenance.py", "training_callback_state.py",
        "lesion_sampling.py", "targeted_sampling.py", "operating_policy.py",
        "compare_model_runs.py", "artifact_io.py", "foundation_common.py",
        "checkpoint_lesion_scores.py", "prepare_siim_diversity.py", "run_wsl_python.sh",
        "run_foundation_experiment.py", "launch_siim_diversity_study.sh", "run_clean_panderm_review.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_marker(directory, name, seen=None):
    seen = set() if seen is None else seen
    identity = (directory / name).resolve()
    if identity in seen:
        raise ValueError("Cyclic completion bindings.")
    seen.add(identity)
    marker = read_json(directory / name)
    if not marker.get("outputs_sha256"):
        raise ValueError("Missing completion artifact bindings.")
    for relative, expected in marker["outputs_sha256"].items():
        path = directory / relative
        if not path.resolve().is_relative_to(directory.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Completed artifact changed or escaped its directory: {path}")
        if path.name.endswith("_complete.json"):
            verify_marker(path.parent, path.name, seen)
    seen.remove(identity)
    return marker


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen study artifact changed: {path}")
    else:
        save_json(path, value)


def training_arguments(output, arm, seed):
    manifest = "base" if arm == "control" else "augmented"
    return ["--manifest", str(output / "data" / f"{manifest}_training_manifest.csv"),
        "--fold-assignments", str(output / "data/study_folds.csv"),
        "--output-root", str(output / f"seed_{seed}" / arm / "training"),
        "--test-fold", "0", "--validation-fold", "5", "--binary-target", "melanoma",
        "--backbone", "efficientnetv2b1", "--weights", "imagenet", "--image-size", "300",
        "--batch-size", "4", "--gradient-accumulation-steps", "4", "--head-epochs", "2",
        "--fine-tune-epochs", "4", "--steps-per-epoch", "1000", "--fine-tune-layers", "100",
        "--learning-rate", "0.0003", "--fine-tune-learning-rate", "0.00001",
        "--head-normalization", "layernorm", "--training-metadata-policy", "unknown",
        "--risk-features", "image_only", "--risk-loss", "bce", "--label-smoothing", "0",
        "--diagnosis-loss-weight", "0.25", "--metadata-modality-dropout", "0",
        "--positive-sampling-fraction", "0.25", "--checkpoint-metric", "lesion_operating",
        "--selection-score", "direct", "--minimum-operating-recall", "0.95",
        "--sampling-policy-file", str(output / "policies" / f"{arm}_{seed}.json"),
        "--skip-keras-validation", "--tta-scheme", "d4_v2", "--tta-transforms", "1",
        "--require-gpu", "--data-workers", "2", "--prefetch-batches", "1", "--seed", str(seed),
        "--mixed-precision", "auto", "--finalization-mode", "none", "--fit-verbose", "2"]


def prepare(output):
    verify_marker(output / "data", "data_complete.json")
    baseline = read_json(output / "baseline/baseline_verification.json")
    if baseline["checkpoint_sha256"] != file_hash(NATURAL / "best_finetune_model.keras"):
        raise ValueError("Verified natural baseline changed.")
    base = pd.read_csv(output / "data/base_training_manifest.csv", low_memory=False)
    augmented = pd.read_csv(output / "data/augmented_training_manifest.csv", low_memory=False)
    base_fit, augmented_fit = [f.loc[f.study_role.eq("fit")].copy() for f in (base, augmented)]
    weights = derive_base_source_weights(base_fit)
    age = pd.to_numeric(base_fit.age_approx, errors="coerce").median()
    if not np.isfinite(age):
        age = 50.
    for seed in SEEDS:
        for arm, frame, masses in (("control", base_fit, weights),
                                  ("siim", augmented_fit, with_added_source(weights))):
            policy = make_policy(frame, masses, seed=seed, head_epochs=2, fine_tune_epochs=4,
                                 steps_per_epoch=1000, batch_size=4, metadata_age_median=float(age))
            immutable_json(output / "policies" / f"{arm}_{seed}.json", policy)
    # Reconstruct canonical mean-logit scores from hash-verified per-image caches.
    natural = load_checkpoint_scores(NATURAL_FEATURES, NATURAL)
    cache = output / "baseline/natural_canonical_scores.csv"
    if not cache.exists():
        save_csv(natural, cache)
    else:
        old = pd.read_csv(cache)
        if not old[KEYS].equals(natural[KEYS]) or not np.array_equal(
                old.direct_probability.astype("float32"), natural.direct_probability.astype("float32")):
            raise ValueError("Natural reference score cache changed.")
    inputs = [output / "data/data_complete.json", output / "baseline/baseline_verification.json", cache,
              ROOT / ".keras/models/efficientnetv2-b1_notop.h5"]
    inputs += sorted((output / "policies").glob("*.json"))
    plan_path = output / "experiment_plan.json"
    registered_at = read_json(plan_path)["preregistered_at"] if plan_path.exists() else now()
    plan = {
        "version": 1, "preregistered_at": registered_at,
        "hypothesis": "Adding patient-controlled SIIM melanoma and non-melanoma diversity at 25% of each class exposure improves specificity at high melanoma sensitivity.",
        "single_changed_factor": "Replace 25% of each class's base-source exposure with SIIM; preserve all other training and inference policies.",
        "initialization": "Fresh ImageNet B1 only; no local historical model weights. Exact pre-training variable hashes must match within seed.",
        "input_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in inputs},
        "code_sha256": {name: file_hash(ROOT / name) for name in CODE},
        "runtime": {"python": sys.version, "packages": {name: importlib.metadata.version(name)
            for name in ("tensorflow", "keras", "numpy", "pandas", "scipy", "scikit-learn", "Pillow", "h5py")}},
        "pilot_seed": 42, "conditional_repeat_seeds": [137, 314], "maximum_runs": 6,
        "budget_per_run": {"head_epochs": 2, "fine_epochs": 4, "microbatches_per_epoch": 1000,
            "batch_size": 4, "accumulation": 4, "image_draws": 24000, "nominal_optimizer_updates": 1500,
            "loss_scaling": "Identical automatic mixed precision policy; report any overflow-skipped updates separately from consumed microbatches."},
        "compute_estimate": "GTX1650 local only: pilot approximately 40-90 minutes training plus data verification/inference; at most three matched pairs, approximately 2-5 hours. Estimate, not deadline.",
        "process_timeout_seconds": 10800,
        "partitions": "Seed20261104 source/any-MEL stratified groups: original train80% fitting/20% model selection; original validation50% calibration/50% scored. SIIM fit only. No partition seed search.",
        "selection": "Highest logged direct-head specificity at 95% selection sensitivity, across best head/fine checkpoints; ties earliest stage/epoch. No calibration/scoring data selects checkpoints.",
        "calibration": "Fixed empirical 97.5% sensitivity on calibration groups only, separately per fitted model. No post-score threshold adjustment.",
        "success": "SIIM vs BOTH matched control and natural reference: >=20% fewer FP, >=95% scored sensitivity, no extra total FN, higher overall/balanced accuracy; each source sensitivity loss<=3pp and extraFN<=1, specificity loss<=3pp.",
        "repeat_rule": "Run seeds137/314 only if pilot passes every primary gate against both references. Robust result requires every seed sensitivity/source/no-extra-FN/accuracy gates, mean >=20% FP cut, and each seed paired specificity CI lower>0 against both references.",
        "uncertainty": "2000 paired group-bootstrap replicates, seed20261104; calibration/scoring independently resampled, thresholds refit per replicate. Conditional on fitted models, not independent confirmation.",
        "stopping": "Finish exactly one pilot pair; stop on failed primary gate. If successful, finish exactly two further matched pairs, then stop regardless of outcome. No architecture, ensemble, threshold, framing, or additional seed search.",
        "failure_handling": "Resume interrupted phases with identical hashes/configuration; protocol changes require a separately documented amendment before further training. Integrity failures stop evaluation; report them without presenting partial outcomes as gains.",
        "limitations": ["All scored data are reused development data; new splitting does not make them fresh confirmation.",
            "Natural reference saw full original training and was selected on original validation; its much larger training budget makes it an absolute target, not the causal comparator.",
            "The new matched control also uses patient-controlled source/class allocation and selection-only direct specificity; historical natural sampling and checkpoint selection differ. Only control versus SIIM isolates the diversity intervention.",
            "Known patient/lesion grouping does not establish complete patient independence when IDs are missing.",
            "SIIM resolution correlates with labels; this pilot measures transfer to base sources, not SIIM deployment performance.",
            "Auxiliary diagnosis supervision remains masked where unavailable; its effective exposure changes with the added data.",
            "Short-budget negative result does not prove that SIIM cannot help with longer training."],
        "test_inference": False, "independent_confirmation_eligible": False, "automatic_promotion": False,
        "arguments": {str(seed): {arm: training_arguments(output, arm, seed) for arm in ("control", "siim")} for seed in SEEDS}}
    immutable_json(plan_path, plan)
    snapshot = output / "code_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name in CODE:
        destination = snapshot / name
        if destination.exists() and file_hash(destination) != plan["code_sha256"][name]:
            raise ValueError("Source snapshot changed.")
        if not destination.exists():
            shutil.copy2(ROOT / name, destination)
    return plan


def check_frozen(plan):
    for name, expected in plan["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Study code changed after freezing: {name}")
    for name, expected in plan["input_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Study input changed after freezing: {name}")


def child_run(output, phase, command, log_path, plan):
    check_frozen(plan)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    started_at = now()
    attempts_path = log_path.with_suffix(".attempts.json")
    attempts = read_json(attempts_path) if attempts_path.exists() else {"attempts": []}
    attempt = {"phase": phase, "started_at": started_at, "status": "running"}
    attempts["attempts"].append(attempt)
    save_json(attempts_path, attempts)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n{now()} {phase}\n")
        log.flush()
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(output / "status.json", {"status": "running", "phase": phase, "pid": child.pid,
            "driver_pid": os.getpid(), "updated_at": now(), "log": str(log_path)})
        print(f"{now()} {phase} PID {child.pid}", flush=True)
        try:
            code = child.wait(timeout=plan["process_timeout_seconds"])
        except BaseException as error:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            attempt.update({"status": "interrupted", "finished_at": now(),
                "elapsed_seconds": time.monotonic() - start, "exit_code": child.returncode, "error": str(error)})
            save_json(attempts_path, attempts)
            raise
    attempt.update({"status": "complete" if code == 0 else "failed", "finished_at": now(),
        "elapsed_seconds": time.monotonic() - start, "exit_code": code})
    save_json(attempts_path, attempts)
    if code:
        raise RuntimeError(f"{phase} exited {code}; see {log_path}")
    return time.monotonic() - start


def select_checkpoint(run):
    choices = []
    for stage, count in (("head", 2), ("finetune", 4)):
        history = pd.read_csv(run / f"training_{stage}.csv")
        if len(history) != count or not np.array_equal(history.epoch, np.arange(count)):
            raise ValueError(f"Incomplete or duplicate {stage} training epochs.")
        values = history.val_operating_score.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite selection metric.")
        index = int(np.argmax(values))
        path = run / f"best_{stage}_model.keras"
        choices.append({"stage": stage, "epoch_one_based": index + 1, "score": float(values[index]),
                        "checkpoint": str(path), "sha256": file_hash(path)})
    selected = max(choices, key=lambda row: row["score"])
    return {"criterion": "direct-head selection specificity@95%; ties earliest stage/epoch",
            "candidates": choices, "selected": selected, "calibration_or_scoring_used": False}


def train_arm(output, plan, seed, arm):
    directory = output / f"seed_{seed}" / arm
    marker = directory / "training_complete.json"
    if marker.exists():
        complete = verify_marker(directory, marker.name)
        return Path(complete["run_dir"])
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) > 1:
        raise ValueError("Ambiguous resume run.")
    command = [sys.executable, str(ROOT / "train_multitask.py"), *plan["arguments"][str(seed)][arm]]
    if runs:
        command += ["--resume-run-dir", str(runs[0])]
    duration = child_run(output, f"seed{seed}_{arm}_training", command, directory / "training.log", plan)
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) != 1:
        raise ValueError("Missing single completed training run.")
    run = runs[0]
    selection = select_checkpoint(run)
    immutable_json(directory / "selection.json", selection)
    artifacts = [p for p in run.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".keras", ".h5"}]
    artifacts += [directory / "selection.json", directory / "training.attempts.json"]
    save_json(marker, {"completed_at": now(), "run_dir": str(run), "last_attempt_runtime_seconds": duration,
        "outputs_sha256": {str(p.relative_to(directory)): file_hash(p) for p in artifacts}})
    return run


def combine_scores(output, seed, role):
    manifest_name = "calibration" if role == "calibration" else "scored"
    expected = lesion_metadata(pd.read_csv(output / "data" / f"{manifest_name}_manifest.csv", low_memory=False))
    frame = expected[KEYS + ["diagnosis", "image_count"]].copy()
    for arm in ARMS:
        path = output / "baseline/natural_canonical_scores.csv" if arm == "natural_reference" else (
            output / f"seed_{seed}" / arm / role / "predictions.csv")
        predictions = pd.read_csv(path)
        detail = predictions[KEYS + ["direct_probability"]]
        frame = frame.merge(detail.rename(columns={"direct_probability": arm}), on=KEYS,
                            how="left", validate="one_to_one")
        if frame[arm].isna().any():
            raise ValueError(f"Missing or mismatched {arm}/{role} score identity.")
        if arm != "natural_reference" and len(predictions) != len(expected):
            raise ValueError("Inference has unexpected extra lesions.")
    return frame


def verify_inference(destination, run, manifest, selected):
    plan = read_json(destination / "inference_plan.json")
    expected = {"model_sha256": selected["sha256"], "selection_checkpoint_sha256_verified": True,
        "metadata_schema_sha256": file_hash(run / "metadata_schema.json"),
        "run_config_sha256": file_hash(run / "run_config.json"), "manifest_sha256": file_hash(manifest),
        "preparation_complete_sha256": file_hash(manifest.parent / "data_complete.json"),
        "study_role": "calibration" if manifest.name == "calibration_manifest.csv" else "scored",
        "batch_size": 4, "image_size": 300, "views": 1, "tta_scheme": "d4_v2",
        "direct_aggregation": "sigmoid_mean_clipped_logit", "clip": 1e-6}
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Completed inference does not match frozen selection, data or recipe.")
    if any(file_hash(ROOT / name) != expected for name, expected in plan["code_sha256"].items()):
        raise ValueError("Completed inference code binding changed.")
    return verify_inference_completed(destination, plan)


def run_pair(output, plan, seed):
    pair = output / f"seed_{seed}"
    if (pair / "pair_complete.json").exists():
        verify_marker(pair, "pair_complete.json")
        return read_json(pair / "report.json")
    runs = {arm: train_arm(output, plan, seed, arm) for arm in ("control", "siim")}
    initial = [read_json(run / "model_initialization.json") for run in runs.values()]
    if initial[0] != initial[1]:
        raise ValueError("Matched arms did not start with identical model variables.")
    schemas = [read_json(run / "metadata_schema.json") for run in runs.values()]
    if schemas[0] != schemas[1]:
        raise ValueError("Matched arms have differing constant unknown metadata.")
    immutable_json(pair / "matched_initialization.json", {"identical": True, "initialization": initial[0],
        "metadata_schema_sha256": file_hash(runs["control"] / "metadata_schema.json")})
    # Freeze calibration thresholds before loading any scored predictions/labels in this phase.
    for role in ("calibration", "scoring"):
        for arm, run in runs.items():
            destination = pair / arm / role
            selected = read_json(pair / arm / "selection.json")["selected"]
            manifest_name = "calibration" if role == "calibration" else "scored"
            manifest = output / "data" / f"{manifest_name}_manifest.csv"
            if (destination / "inference_complete.json").exists():
                verify_inference(destination, run, manifest, selected)
                continue
            command = [sys.executable, str(ROOT / "evaluate_siim_diversity_gpu.py"),
                "--model", selected["checkpoint"], "--expected-model-sha256", selected["sha256"], "--run-dir", str(run),
                "--manifest", str(manifest),
                "--output", str(destination), "--seed", str(seed)]
            child_run(output, f"seed{seed}_{arm}_{role}", command, pair / arm / f"{role}.log", plan)
            verify_inference(destination, run, manifest, selected)
        if role == "calibration":
            calibration = combine_scores(output, seed, role)
            thresholds = {arm: fit_recall_threshold(calibration.target, calibration[arm], .975) for arm in ARMS}
            immutable_json(pair / "frozen_operating_policy.json", {"target": .975, "thresholds": thresholds,
                "calibration_manifest_sha256": file_hash(output / "data/calibration_manifest.csv"),
                "score": "canonical direct-head probability", "scored_labels_used": False})
    scoring = combine_scores(output, seed, "scoring")
    report, decisions = evaluate_siim_study(calibration, scoring)
    if report["thresholds"] != read_json(pair / "frozen_operating_policy.json")["thresholds"]:
        raise ValueError("Evaluation changed frozen operating policy.")
    report["seed"] = seed
    report["plan_fingerprint"] = fingerprint(plan)
    save_json(pair / "report.json", report)
    save_csv(calibration, pair / "calibration_scores.csv")
    save_csv(scoring, pair / "scoring_scores.csv")
    save_csv(decisions, pair / "scored_decisions.csv")
    names = ["report.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv",
             "frozen_operating_policy.json", "matched_initialization.json"]
    names += [f"{arm}/{name}" for arm in ("control", "siim") for name in
              ("selection.json", "training_complete.json", "calibration/inference_complete.json", "scoring/inference_complete.json",
               "calibration.attempts.json", "scoring.attempts.json")]
    save_json(pair / "pair_complete.json", {"completed_at": now(), "seed": seed,
        "outputs_sha256": {name: file_hash(pair / name) for name in names}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare_only:
        prepare(output)
        return
    import fcntl
    from run_foundation_experiment import assert_idle
    with (ROOT / "artifacts/recovery_pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_idle()
        started = time.monotonic()
        try:
            plan = prepare(output)
            if (output / "study_complete.json").exists():
                verify_marker(output, "study_complete.json")
                print("Bounded study already complete.", flush=True)
                return
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]["pilot_success"]:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
                decision = summarize_repeats(reports)
            else:
                decision = {"accepted": False, "reason": "Pilot failed at least one preregistered primary gate; conditional repeat seeds not run.",
                            "comparisons": reports[42]["comparisons"]}
            save_json(output / "study_result.json", {"decision": decision, "completed_seeds": list(reports),
                "unattempted_seeds": [s for s in SEEDS if s not in reports], "independent_confirmation": False,
                "automatic_promotion": False, "last_driver_runtime_seconds": time.monotonic() - started})
            names = ["experiment_plan.json", "study_result.json"] + [f"seed_{seed}/pair_complete.json" for seed in reports]
            save_json(output / "study_complete.json", {"completed_at": now(), "status": "complete",
                "outputs_sha256": {name: file_hash(output / name) for name in names}})
            save_json(output / "status.json", {"status": "complete", "updated_at": now(), "completed_seeds": list(reports)})
            print(json.dumps(read_json(output / "study_result.json"), indent=2), flush=True)
        except BaseException as error:
            save_json(output / "status.json", {"status": "failed", "error": str(error), "updated_at": now()})
            raise


if __name__ == "__main__":
    main()
