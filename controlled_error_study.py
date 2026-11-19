"""Run one audit-justified, matched false-positive study with frozen evaluation rules."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

from artifact_io import save_csv
from compare_model_runs import file_hash
from controlled_sampling import derive_base_source_weights, make_policy
from development_evaluation import fit_recall_threshold
from foundation_common import KEYS, ROOT, fingerprint, lesion_metadata, save_json
import run_siim_diversity_study as legacy
from siim_diversity_evaluation import evaluate_siim_study, summarize_repeats

OUTPUT = ROOT / "artifacts/training_error_study_20261104"
ORIGIN = ROOT / "artifacts/siim_diversity_20261104"
ARMS = ("control", "candidate", "natural_reference")
SEEDS = (42, 137, 314)
CODE = tuple(dict.fromkeys((*legacy.CODE, "controlled_error_study.py",
    "controlled_error_sampling.py", "train_error_study.py", "launch_controlled_error_study.sh",
    "test_controlled_error_study.py", "test_controlled_error_sampling.py")))
DATA_FILES = ("base_training_manifest.csv", "study_folds.csv", "calibration_manifest.csv",
    "scored_manifest.csv", "model_selection_manifest.csv", "partitions.csv")
now, read_json = legacy.now, legacy.read_json
immutable_json, verify_marker = legacy.immutable_json, legacy.verify_marker
check_frozen, child_run = legacy.check_frozen, legacy.child_run
select_checkpoint, verify_inference = legacy.select_checkpoint, legacy.verify_inference


def training_arguments(output, arm, seed):
    if arm not in {"control", "candidate"}:
        raise ValueError("Unknown controlled experiment arm.")
    arguments = legacy.training_arguments(output, "control", seed)
    for flag, value in {
        "--output-root": str(output / f"seed_{seed}" / arm / "training"),
        "--sampling-policy-file": str(output / "policies" / f"{arm}_{seed}.json"),
    }.items():
        arguments[arguments.index(flag) + 1] = value
    return arguments


def verified_copy(source, destination, expected):
    if file_hash(source) != expected:
        raise ValueError(f"Source artifact changed: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_hash(destination) != expected:
            raise ValueError(f"Copied artifact changed: {destination}")
    else:
        shutil.copy2(source, destination)
    if file_hash(destination) != expected:
        raise ValueError(f"Copy verification failed: {destination}")


def audit_decision(output):
    directory = output / "audit"
    path = directory / "audit_decision.json"
    decision = read_json(path)
    required = {"candidate_kind", "hypothesis", "single_changed_factor", "audit_complete_sha256",
                "weights_file", "weights_sha256", "allowed_diagnoses", "training_only",
                "scored_or_calibration_data_used", "audit_candidate_gate_passed"}
    if not required.issubset(decision):
        raise ValueError("Audit decision lacks candidate justification or immutable weight bindings.")
    if decision["candidate_kind"] != "capped_hard_negative":
        raise ValueError("This bounded driver implements only the audit-justified capped-negative experiment.")
    if (decision["training_only"] is not True or decision["scored_or_calibration_data_used"] is not False
            or decision["audit_candidate_gate_passed"] is not True):
        raise ValueError("Candidate lacks a passed training-only audit gate.")
    for key in ("hypothesis", "single_changed_factor"):
        if not isinstance(decision[key], str) or not decision[key].strip():
            raise ValueError("Audit hypothesis and single changed factor must be explicit.")
    if file_hash(directory / "audit_complete.json") != decision["audit_complete_sha256"]:
        raise ValueError("Audit completion changed after candidate selection.")
    marker = verify_marker(directory, "audit_complete.json")
    if marker.get("status") != "complete":
        raise ValueError("Training-only audit is not complete.")
    weight_path = directory / decision["weights_file"]
    if not weight_path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Audit weight path escapes its artifact directory.")
    expected = decision["weights_sha256"]
    if marker["outputs_sha256"].get(decision["weights_file"]) != expected or file_hash(weight_path) != expected:
        raise ValueError("Candidate weights are not bound to completed training-only audit.")
    if not decision["allowed_diagnoses"] or not set(decision["allowed_diagnoses"]) <= {"NV", "BKL"}:
        raise ValueError("The bounded hypothesis permits only known NV/BKL negative weights.")
    return decision, weight_path


def prepare(output):
    """Bind audit first, copy established metadata, and freeze every run before training."""
    from controlled_error_sampling import make_error_policy

    output.mkdir(parents=True, exist_ok=True)
    decision, weight_path = audit_decision(output)
    origin_data = verify_marker(ORIGIN / "data", "data_complete.json")
    origin_plan = read_json(ORIGIN / "experiment_plan.json")
    for name in DATA_FILES:
        verified_copy(ORIGIN / "data" / name, output / "data" / name,
                      origin_data["outputs_sha256"][name])
    data_marker = {"status": "complete", "preparation": "Exact copies of the previously verified partitions; no new split or image preprocessing.",
        "origin_data_complete_sha256": file_hash(ORIGIN / "data/data_complete.json"),
        "outputs_sha256": {name: file_hash(output / "data" / name) for name in DATA_FILES},
        "image_verification": "Original completed byte inventory retained; training-only audit separately verifies opened images.",
        "opened_protected_images": False, "clinical_independence_claim": False}
    immutable_json(output / "data/data_complete.json", data_marker)
    for name in ("baseline_verification.json", "natural_canonical_scores.csv"):
        source = ORIGIN / "baseline" / name
        expected = origin_plan["input_sha256"][str(source.relative_to(ROOT)).replace("\\", "/")]
        verified_copy(source, output / "baseline" / name, expected)
    baseline = read_json(output / "baseline/baseline_verification.json")
    if file_hash(legacy.NATURAL / "best_finetune_model.keras") != baseline["checkpoint_sha256"]:
        raise ValueError("Natural reference checkpoint changed.")

    frame = pd.read_csv(output / "data/base_training_manifest.csv", low_memory=False)
    fitting = frame.loc[frame.study_role.eq("fit")].copy()
    weights = pd.read_csv(weight_path)
    source_weights = derive_base_source_weights(fitting)
    median = pd.to_numeric(fitting.age_approx, errors="coerce").median()
    median = float(median) if np.isfinite(median) else 50.
    for seed in SEEDS:
        kwargs = dict(seed=seed, head_epochs=2, fine_tune_epochs=4, steps_per_epoch=1000,
                      batch_size=4, metadata_age_median=median)
        policies = {"control": make_policy(fitting, source_weights, **kwargs),
            "candidate": make_error_policy(fitting, source_weights, weights,
                weights_sha256=decision["weights_sha256"],
                allowed_diagnoses=tuple(decision["allowed_diagnoses"]), **kwargs)}
        for arm, policy in policies.items():
            immutable_json(output / "policies" / f"{arm}_{seed}.json", policy)
    inputs = [output / "audit/audit_decision.json", output / "audit/audit_complete.json", weight_path,
        output / "data/data_complete.json", output / "baseline/baseline_verification.json",
        output / "baseline/natural_canonical_scores.csv", ORIGIN / "data/data_complete.json",
        ORIGIN / "experiment_plan.json", ROOT / ".keras/models/efficientnetv2-b1_notop.h5"]
    inputs += [output / "data" / name for name in DATA_FILES]
    inputs += sorted((output / "policies").glob("*.json"))
    plan_path = output / "experiment_plan.json"
    registered_at = read_json(plan_path)["preregistered_at"] if plan_path.exists() else now()
    plan = {"version": 1, "preregistered_at": registered_at,
        "hypothesis": decision["hypothesis"], "single_changed_factor": decision["single_changed_factor"],
        "audit_decision": decision,
        "initialization": "Fresh ImageNet B1, identical seed/model variable hash within each matched pair; no project checkpoint initialization.",
        "input_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in inputs},
        "code_sha256": {name: file_hash(ROOT / name) for name in CODE},
        "runtime": {"python": sys.version, "packages": {name: importlib.metadata.version(name)
            for name in ("tensorflow", "keras", "numpy", "pandas", "scipy", "scikit-learn", "Pillow", "h5py")}},
        "pilot_seed": 42, "conditional_repeat_seeds": [137, 314], "maximum_runs": 6,
        "budget_per_run": {"head_epochs": 2, "fine_epochs": 4, "microbatches_per_epoch": 1000,
            "batch_size": 4, "accumulation": 4, "image_draws": 24000, "nominal_optimizer_updates": 1500,
            "loss_scaling": "Identical mixed precision; record overflow-skipped updates and consumed batches separately."},
        "compute_estimate": "Local GTX1650: approximately 60 minutes training plus 20 minutes inference for one matched pair, based on prior measured runs; up to three pairs if pilot passes. Audit compute recorded separately. No paid services.",
        "process_timeout_seconds": 10800,
        "partitions": "Exact previous source/group partitions: original train80% fit/20% selection; original validation50% calibration/50% scoring. Audit uses only original training groups. No SIIM additions or split search.",
        "selection": "Best direct-head specificity at95% sensitivity on inner model-selection cohort across head/fine stages; ties retain earliest epoch/stage. No calibration/scoring checkpoint selection.",
        "calibration": "97.5% empirical melanoma sensitivity on separate calibration groups; all thresholds frozen before scored inference and never adjusted from scored labels.",
        "success": "Candidate vs BOTH matched control and natural reference: >=20% fewerFP, >=95% sensitivity, no extra totalFN, higher accuracy and balanced accuracy; each source sensitivity loss<=3pp AND extraFN<=1, specificity loss<=3pp.",
        "repeat_rule": "Run seeds137/314 only if every pilot primary/source gate passes against both references. Every repeated seed must pass sensitivity/no-extraFN/source/accuracy gates; meanFP reduction>=20%; each paired specificity95%CI lower>0.",
        "uncertainty": "2000 paired group bootstrap replicates, seed20261104, independently resample calibration and scoring and refit thresholds. Conditional on fitted models and reused development data.",
        "stopping": "Complete one matched pilot pair. Stop if any primary gate fails. If all pass, complete exactly two further matched pairs and then stop. No additional candidate, budget, threshold, or seed search.",
        "evaluation_implementation": "Unchanged siim_diversity_evaluation functions; candidate temporarily aliases the legacy siim column internally, with exact arm keys renamed back in saved reports. This study contains no SIIM data.",
        "failure_handling": "Content-verified resume only; integrity failures stop scoring. Any amendment must be documented before further affected training; never reinterpret a failed candidate as success.",
        "limitations": ["Development scoring has been repeatedly inspected; this is not independent confirmation.",
            "Natural reference had a larger training budget and validation-based checkpoint selection; only the matched comparison isolates the intervention.",
            "Known patient/lesion grouping cannot establish independence where patient IDs are absent; DERM lesion IDs are image proxies.",
            "Training-only error mining does not establish that a suspicious medical label is wrong. Labels remain unchanged.",
            "A short-budget negative result does not prove a technological performance ceiling."],
        "test_inference": False, "independent_confirmation_eligible": False, "automatic_promotion": False,
        "arguments": {str(seed): {arm: training_arguments(output, arm, seed)
            for arm in ("control", "candidate")} for seed in SEEDS}}
    immutable_json(plan_path, plan)
    for name in CODE:
        verified_copy(ROOT / name, output / "code_snapshot" / name, plan["code_sha256"][name])
    return plan


def rename_evaluator_arm(value):
    if isinstance(value, dict):
        return {("candidate" if key == "siim" else key): rename_evaluator_arm(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rename_evaluator_arm(item) for item in value]
    return "candidate" if isinstance(value, str) and value == "siim" else value


def evaluate_candidate(calibration, scoring, **kwargs):
    report, decisions = evaluate_siim_study(calibration.rename(columns={"candidate": "siim"}),
        scoring.rename(columns={"candidate": "siim"}), **kwargs)
    report = rename_evaluator_arm(report)
    report["evaluator_candidate_alias"] = "Legacy siim input column represents the candidate; no SIIM data are used."
    decisions["arm"] = decisions.arm.replace({"siim": "candidate"})
    return report, decisions


def train_arm(output, plan, seed, arm):
    directory = output / f"seed_{seed}" / arm
    marker = directory / "training_complete.json"
    if marker.exists():
        return Path(verify_marker(directory, marker.name)["run_dir"])
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) > 1:
        raise ValueError("Ambiguous resume run.")
    command = [sys.executable, str(ROOT / "train_error_study.py"), *plan["arguments"][str(seed)][arm]]
    if runs:
        command += ["--resume-run-dir", str(runs[0])]
    duration = child_run(output, f"seed{seed}_{arm}_training", command, directory / "training.log", plan)
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one completed training run.")
    run = runs[0]
    selection = select_checkpoint(run)
    immutable_json(directory / "selection.json", selection)
    artifacts = [p for p in run.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".keras", ".h5"}]
    artifacts += [directory / "selection.json", directory / "training.attempts.json"]
    save_json(marker, {"completed_at": now(), "run_dir": str(run), "last_attempt_runtime_seconds": duration,
        "outputs_sha256": {str(p.relative_to(directory)): file_hash(p) for p in artifacts}})
    return run


def combine_scores(output, seed, role):
    manifest = "calibration" if role == "calibration" else "scored"
    expected = lesion_metadata(pd.read_csv(output / "data" / f"{manifest}_manifest.csv", low_memory=False))
    frame = expected[KEYS + ["diagnosis", "image_count"]].copy()
    for arm in ARMS:
        path = output / "baseline/natural_canonical_scores.csv" if arm == "natural_reference" else (
            output / f"seed_{seed}" / arm / role / "predictions.csv")
        predictions = pd.read_csv(path)
        frame = frame.merge(predictions[KEYS + ["direct_probability"]].rename(columns={"direct_probability": arm}),
            on=KEYS, how="left", validate="one_to_one")
        if frame[arm].isna().any() or (arm != "natural_reference" and len(predictions) != len(expected)):
            raise ValueError(f"Mismatched prediction identities for {arm}/{role}.")
    return frame


def freeze_operating_policy(pair, calibration_manifest, thresholds):
    path = pair / "frozen_operating_policy.json"
    frozen_at = read_json(path)["frozen_at"] if path.exists() else now()
    policy = {"target": .975, "thresholds": thresholds, "frozen_at": frozen_at,
        "calibration_manifest_sha256": file_hash(calibration_manifest),
        "score": "canonical direct-head probability", "scored_labels_used": False}
    immutable_json(path, policy)
    return policy


def bind_scoring_policy(pair, arm):
    policy_path = pair / "frozen_operating_policy.json"
    policy = read_json(policy_path)
    if policy["target"] != .975 or policy["scored_labels_used"] is not False or set(policy["thresholds"]) != set(ARMS):
        raise ValueError("Scoring requires a complete frozen operating policy.")
    destination = pair / arm / "scoring_policy_binding.json"
    if not destination.exists() and (pair / arm / "scoring/inference_complete.json").exists():
        raise ValueError("Completed scoring lacks its pre-inference policy binding.")
    bound_at = read_json(destination)["bound_at"] if destination.exists() else now()
    value = {"policy_sha256": file_hash(policy_path), "frozen_at": policy["frozen_at"],
        "bound_at": bound_at, "scored_labels_used_to_freeze": False}
    immutable_json(destination, value)
    return value


def run_pair(output, plan, seed):
    pair = output / f"seed_{seed}"
    if (pair / "pair_complete.json").exists():
        verify_marker(pair, "pair_complete.json")
        return read_json(pair / "report.json")
    runs = {arm: train_arm(output, plan, seed, arm) for arm in ("control", "candidate")}
    initial = [read_json(run / "model_initialization.json") for run in runs.values()]
    if initial[0] != initial[1]:
        raise ValueError("Matched model initialization differs.")
    schemas = [read_json(run / "metadata_schema.json") for run in runs.values()]
    if schemas[0] != schemas[1]:
        raise ValueError("Matched unknown-metadata schemas differ.")
    immutable_json(pair / "matched_initialization.json", {"identical": True, "initialization": initial[0],
        "metadata_schema_sha256": file_hash(runs["control"] / "metadata_schema.json")})
    for role in ("calibration", "scoring"):
        for arm, run in runs.items():
            destination = pair / arm / role
            if role == "scoring":
                bind_scoring_policy(pair, arm)
            selected = read_json(pair / arm / "selection.json")["selected"]
            manifest = output / "data" / ("calibration_manifest.csv" if role == "calibration" else "scored_manifest.csv")
            if (destination / "inference_complete.json").exists():
                verify_inference(destination, run, manifest, selected)
                continue
            command = [sys.executable, str(ROOT / "evaluate_siim_diversity_gpu.py"),
                "--model", selected["checkpoint"], "--expected-model-sha256", selected["sha256"],
                "--run-dir", str(run), "--manifest", str(manifest), "--output", str(destination), "--seed", str(seed)]
            child_run(output, f"seed{seed}_{arm}_{role}", command, pair / arm / f"{role}.log", plan)
            verify_inference(destination, run, manifest, selected)
        if role == "calibration":
            calibration = combine_scores(output, seed, role)
            thresholds = {arm: fit_recall_threshold(calibration.target, calibration[arm], .975) for arm in ARMS}
            freeze_operating_policy(pair, output / "data/calibration_manifest.csv", thresholds)
    scoring = combine_scores(output, seed, "scoring")
    report, decisions = evaluate_candidate(calibration, scoring)
    if report["thresholds"] != read_json(pair / "frozen_operating_policy.json")["thresholds"]:
        raise ValueError("Evaluation changed the frozen operating policy.")
    report["seed"], report["plan_fingerprint"] = seed, fingerprint(plan)
    save_json(pair / "report.json", report)
    save_csv(calibration, pair / "calibration_scores.csv")
    save_csv(scoring, pair / "scoring_scores.csv")
    save_csv(decisions, pair / "scored_decisions.csv")
    names = ["report.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv",
        "frozen_operating_policy.json", "matched_initialization.json"]
    names += [f"{arm}/{name}" for arm in ("control", "candidate") for name in
        ("selection.json", "training_complete.json", "calibration/inference_complete.json",
         "scoring/inference_complete.json", "calibration.attempts.json", "scoring.attempts.json")]
    names += [f"{arm}/scoring_policy_binding.json" for arm in ("control", "candidate")]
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
                print("Bounded error study already complete.", flush=True)
                return
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]["pilot_success"]:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
                decision = summarize_repeats(reports)
            else:
                decision = {"accepted": False,
                    "reason": "Pilot failed a preregistered primary gate; conditional repeats not run.",
                    "comparisons": reports[42]["comparisons"]}
            save_json(output / "study_result.json", {"decision": decision,
                "completed_seeds": list(reports), "unattempted_seeds": [s for s in SEEDS if s not in reports],
                "independent_confirmation": False, "automatic_promotion": False,
                "last_driver_runtime_seconds": time.monotonic() - started})
            names = ["experiment_plan.json", "study_result.json", "data/data_complete.json", "audit/audit_complete.json",
                "audit/audit_decision.json"] + [f"seed_{seed}/pair_complete.json" for seed in reports]
            names += [f"code_snapshot/{name}" for name in CODE]
            save_json(output / "study_complete.json", {"completed_at": now(), "status": "complete",
                "outputs_sha256": {name: file_hash(output / name) for name in names}})
            save_json(output / "status.json", {"status": "complete", "updated_at": now(), "completed_seeds": list(reports)})
            print(json.dumps(read_json(output / "study_result.json"), indent=2), flush=True)
        except BaseException as error:
            save_json(output / "status.json", {"status": "failed", "error": str(error), "updated_at": now()})
            raise


if __name__ == "__main__":
    main()
