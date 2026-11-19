"""One predeclared prefix-preserving budget fallback, conditional on the first pilot failing."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

from artifact_io import save_csv
from compare_model_runs import file_hash
from controlled_sampling import METADATA_COLUMNS, canonical_frame, derive_base_source_weights, digest, load_policy, make_policy
from development_evaluation import fit_recall_threshold
from budget_extension_sampling import make_extended_policy
from foundation_common import KEYS, ROOT, fingerprint, lesion_metadata, runtime_path, save_json
import controlled_error_study as previous
import run_siim_diversity_study as legacy
from siim_diversity_evaluation import summarize_repeats

OUTPUT = ROOT / "artifacts/budget_extension_20261106"
ORIGIN = ROOT / "artifacts/training_error_study_20261104"
PREFLIGHT = ROOT / "artifacts/source_allocation_20261106/preflight_verification.json"
PROGRAM = ROOT / "artifacts/improvement_program_20261106.json"
PROGRAM_SHA256 = "8b218c81dcbffc41c9ebf383b218c3cc7731f49866b7c3a8380e26d14ff7b45b"
FIRST = ROOT / "artifacts/source_independence_20261106"
ARMS = ("control", "candidate", "natural_reference")
SEEDS = (42, 137, 314)
CODE = tuple(dict.fromkeys((*previous.CODE, "budget_extension_study.py", "test_budget_extension_study.py",
    "launch_budget_extension_study.sh", "train_budget_extension.py", "budget_extension_sampling.py",
    "test_budget_extension_sampling.py", "preflight_source_allocation_20261106.py", "verify_controlled_error_study.py")))
DATA_FILES = previous.DATA_FILES
ARTIFACT_ARGUMENTS = {"--manifest", "--fold-assignments", "--output-root", "--sampling-policy-file"}
now, read_json = legacy.now, legacy.read_json
immutable_json, verify_marker = legacy.immutable_json, legacy.verify_marker
check_frozen, child_run = legacy.check_frozen, legacy.child_run
verified_copy, evaluate_candidate = previous.verified_copy, previous.evaluate_candidate


def local_path(value):
    value = str(value).replace("\\", "/")
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", value)
    if os.name == "nt" and match:
        return Path(match.group(1).upper() + ":/" + match.group(2))
    return runtime_path(value)


def project_path(value, allowed=ROOT):
    path = local_path(value)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(Path(allowed).resolve()):
        raise ValueError("Referenced artifact escapes its permitted project directory.")
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def runtime_versions():
    return {"python": sys.version, "packages": {name: importlib.metadata.version(name)
        for name in ("tensorflow", "keras", "numpy", "pandas", "scipy", "scikit-learn", "Pillow", "h5py")}}


def training_arguments(output, arm, seed):
    arguments = previous.training_arguments(output, arm, seed)
    if arm == "candidate":
        arguments[arguments.index("--fine-tune-epochs") + 1] = "12"
    return arguments


def argument_map(arguments):
    result, index = {}, 0
    while index < len(arguments):
        key = arguments[index]
        if not key.startswith("--") or key in result:
            raise ValueError("Malformed or duplicate training argument.")
        if index + 1 < len(arguments) and not arguments[index + 1].startswith("--"):
            result[key], index = arguments[index + 1], index + 2
        else:
            result[key], index = True, index + 1
    return result


def match_training_arguments(reference, expected, config):
    before, after = argument_map(reference), argument_map(expected)
    if {k: v for k, v in before.items() if k not in ARTIFACT_ARGUMENTS} != {
            k: v for k, v in after.items() if k not in ARTIFACT_ARGUMENTS}:
        raise ValueError("Reused control has a differing training recipe.")
    if set(before) != set(after):
        raise ValueError("Reused control argument coverage differs.")
    for flag, value in before.items():
        key = flag[2:].replace("-", "_")
        if key not in config:
            raise ValueError(f"Actual reused configuration omits {flag}.")
        actual = config[key]
        if flag in ARTIFACT_ARGUMENTS:
            if project_path(actual) != project_path(value):
                raise ValueError(f"Actual reused configuration changed {flag}.")
            if flag != "--output-root" and file_hash(project_path(value)) != file_hash(project_path(after[flag])):
                raise ValueError(f"Matched artifact contents differ for {flag}.")
        elif isinstance(actual, bool):
            if actual is not value:
                raise ValueError(f"Actual reused Boolean differs for {flag}.")
        elif isinstance(actual, (int, float)):
            if float(actual) != float(value):
                raise ValueError(f"Actual reused numeric setting differs for {flag}.")
        elif actual != value:
            raise ValueError(f"Actual reused setting differs for {flag}.")
    if config.get("warm_start_model") is not None or config.get("weights") != "imagenet":
        raise ValueError("Reused control must be fresh ImageNet initialized.")
    if config.get("mixed_precision_policy") != "mixed_float16" or config.get("hard_negative_weights") is not None:
        raise ValueError("Reused control has an unsupported precision or hard-negative policy.")


def verify_preflight_reference(output):
    """Reuse the original preflight evidence explicitly; recheck every bound byte."""
    preflight = read_json(PREFLIGHT)
    if preflight.get("status") != "passed" or preflight.get("issues") != [] or preflight.get("original_study") != relative(ORIGIN):
        raise ValueError("Verified original-study preflight is required.")
    if preflight["original_study_complete_sha256"] != file_hash(ORIGIN / "study_complete.json"):
        raise ValueError("Original study completion changed after preflight.")
    if not preflight.get("checked_sha256"):
        raise ValueError("Original preflight lacks checked artifact bindings.")
    for name, expected in preflight["checked_sha256"].items():
        if file_hash(project_path(name)) != expected:
            raise ValueError(f"Preflight artifact changed: {name}")
    reference = {"kind": "external_completed_preflight", "origin_path": relative(PREFLIGHT),
        "origin_sha256": file_hash(PREFLIGHT), "new_full_verifier_run": False,
        "all_bound_hashes_rechecked": True, "checked_artifact_count": len(preflight["checked_sha256"]),
        "interpretation": "The November6 source-allocation preflight verifies the same immutable November4 reference study. Its original record is reused without rewriting it; all bound hashes are checked again."}
    immutable_json(output / "preflight_reference.json", reference)
    return preflight


def completion_bindings(directory, marker_name, seen=None):
    """Flatten recursively bound completion files, preserving their original locations."""
    directory = Path(directory).resolve()
    marker_path = directory / marker_name
    seen = set() if seen is None else seen
    if marker_path in seen:
        raise ValueError("Cyclic external completion references.")
    seen.add(marker_path)
    marker = read_json(marker_path)
    if not marker.get("outputs_sha256"):
        raise ValueError("External completion lacks artifact bindings.")
    result = {relative(marker_path): file_hash(marker_path)}
    for name, expected in marker["outputs_sha256"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or file_hash(path) != expected:
            raise ValueError("External completion artifact changed or escaped its directory.")
        result[relative(path)] = expected
        if path.name.endswith("_complete.json"):
            result.update(completion_bindings(path.parent, path.name, seen))
    seen.remove(marker_path)
    return result


def verify_external_record(record):
    if record.get("reuse_kind") != "external_completed_control" or record.get("seed") != 42:
        raise ValueError("Only the fixed seed42 completed control may be reused.")
    if record.get("new_training") is not False or record.get("new_inference") is not False:
        raise ValueError("External reuse must not be represented as new computation.")
    control = project_path(record["origin_control_directory"], ORIGIN)
    if control != (ORIGIN / "seed_42/control").resolve():
        raise ValueError("An unplanned completed control was substituted.")
    expected_markers = {relative(control / name) for name in ("training_complete.json",
        "calibration/inference_complete.json", "scoring/inference_complete.json")}
    if set(record.get("completion_markers", [])) != expected_markers or set(record.get("predictions", {})) != {"calibration", "scoring"}:
        raise ValueError("External control must bind training and both original prediction phases.")
    for name, expected in record["files_sha256"].items():
        if file_hash(project_path(name, ORIGIN)) != expected:
            raise ValueError(f"External control artifact changed: {name}")
    for marker in record["completion_markers"]:
        path = project_path(marker, control)
        actual = completion_bindings(path.parent, path.name)
        if any(record["files_sha256"].get(name) != value for name, value in actual.items()):
            raise ValueError("External reference omits or changes a completed artifact binding.")
    run = project_path(record["run_dir"], control / "training")
    if run != project_path(read_json(control / "training_complete.json")["run_dir"], control / "training"):
        raise ValueError("External run identity differs from its completion record.")
    selection = read_json(control / "selection.json")["selected"]
    expected_selection = {**selection, "checkpoint": relative(project_path(selection["checkpoint"], run))}
    if expected_selection != record["selected"] or file_hash(project_path(record["selected"]["checkpoint"], run)) != selection["sha256"]:
        raise ValueError("External selected checkpoint identity changed.")
    for role, detail in record["predictions"].items():
        path = project_path(detail["path"], control / role)
        if path != (control / role / "predictions.csv").resolve() or record["files_sha256"].get(relative(path)) != detail["sha256"] or file_hash(path) != detail["sha256"]:
            raise ValueError("External prediction cache lacks its original completion binding.")
    return run


def make_external_record(output, fitting, runtime):
    control = ORIGIN / "seed_42/control"
    origin_plan = read_json(ORIGIN / "experiment_plan.json")
    if runtime != origin_plan["runtime"]:
        raise ValueError("Current Python/packages differ from the completed control runtime.")
    for name, expected in origin_plan["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Completed-control code dependency changed: {name}")
    marker = verify_marker(control, "training_complete.json")
    run = project_path(marker["run_dir"], control / "training")
    config = read_json(run / "run_config.json")
    match_training_arguments(origin_plan["arguments"]["42"]["control"], training_arguments(output, "control", 42), config)
    policy_path = output / "policies/control_42.json"
    old_policy_path = ORIGIN / "policies/control_42.json"
    if file_hash(policy_path) != file_hash(old_policy_path) or config["sampling_policy_file_sha256"] != file_hash(policy_path):
        raise ValueError("Control sampling policy, metadata, or complete draw schedule differs.")
    current_policy, current_draws = load_policy(policy_path, fitting)
    from controlled_error_sampling import load_policy as historical_wrapper_policy
    old_policy, old_draws = historical_wrapper_policy(old_policy_path, fitting)
    if current_policy != old_policy or any(not np.array_equal(current_draws[k], old_draws[k]) for k in current_draws):
        raise ValueError("Historical v1 wrapper differs from the unchanged sampler.")
    schema = read_json(run / "metadata_schema.json")
    if schema["age_median"] != current_policy["metadata_age_median"]:
        raise ValueError("Reused control unknown-metadata median differs.")
    selected = read_json(control / "selection.json")["selected"]
    markers = [control / "training_complete.json"]
    predictions = {}
    for role, manifest_name in (("calibration", "calibration"), ("scoring", "scored")):
        manifest = ORIGIN / "data" / f"{manifest_name}_manifest.csv"
        if file_hash(manifest) != file_hash(output / "data" / manifest.name):
            raise ValueError("Reused evaluation split differs from this study.")
        legacy.verify_inference(control / role, run, manifest, selected)
        markers.append(control / role / "inference_complete.json")
        path = control / role / "predictions.csv"
        predictions[role] = {"path": relative(path), "sha256": file_hash(path)}
    frozen_path = ORIGIN / "seed_42/frozen_operating_policy.json"
    old_frozen = read_json(frozen_path)
    if old_frozen["target"] != .975 or old_frozen["scored_labels_used"] is not False or old_frozen["calibration_manifest_sha256"] != file_hash(output / "data/calibration_manifest.csv"):
        raise ValueError("Historical control operating policy differs.")
    bindings = {}
    for marker_path in markers:
        bindings.update(completion_bindings(marker_path.parent, marker_path.name))
    for path in (ORIGIN / "experiment_plan.json", old_policy_path, ORIGIN / "data/data_complete.json", frozen_path,
            *[ORIGIN / "data" / name for name in DATA_FILES]):
        bindings[relative(path)] = file_hash(path)
    selected = {**selected, "checkpoint": relative(project_path(selected["checkpoint"], run))}
    record = {"version": 1, "reuse_kind": "external_completed_control", "seed": 42,
        "origin_control_directory": relative(control), "run_dir": relative(run), "selected": selected,
        "completion_markers": [relative(path) for path in markers], "files_sha256": bindings,
        "predictions": predictions, "initialization": read_json(run / "model_initialization.json"),
        "metadata_schema_sha256": file_hash(run / "metadata_schema.json"), "runtime": runtime,
        "historical_frozen_policy": {"path": relative(frozen_path), "sha256": file_hash(frozen_path),
            "control_threshold": old_frozen["thresholds"]["control"], "frozen_at": old_frozen["frozen_at"]},
        "matched_inputs": {name: file_hash(output / "data" / name) for name in DATA_FILES},
        "control_policy_sha256": file_hash(policy_path), "current_arguments": training_arguments(output, "control", 42),
        "historical_wrapper": "Pinned train_error_study.py v1 route delegates to controlled_sampling; exact policies/aligned schedules verified equal.",
        "new_training": False, "new_inference": False, "scored_cache_predates_current_threshold_freeze": True,
        "interpretation": "Explicit reuse of the fixed completed control and original cached predictions. Original inference plans remain at their historical locations; no copied cache is represented as new inference."}
    verify_external_record(record)
    immutable_json(output / "seed_42/control/external_control.json", record)
    return record


def verify_budget_prefix(control, candidate):
    head, fine = control["stages"]["head"], control["stages"]["finetune"]
    longer = candidate["stages"]["finetune"]
    if control["version"] != 1 or candidate["version"] != 3:
        raise ValueError("Budget comparison requires original V1 and extended V3 policies.")
    if (candidate["stages"]["head"] != head or head["epochs"] != 2 or fine["epochs"] != 4
            or longer["epochs"] != 12 or len(fine["draw_indices"]) != 16000
            or len(longer["draw_indices"]) != 48000
            or longer["draw_indices"][:16000] != fine["draw_indices"]):
        raise ValueError("Budget extension changed the original complete training prefix.")
    for key in ("metadata_sha256", "metadata_age_median", "source_probabilities_given_class", "images", "positive_fraction"):
        if candidate[key] != control[key]:
            raise ValueError("Budget extension changed the original sampling distribution.")
    return {"head_identical": True, "first_16000_fine_draws_identical": True,
        "control_policy_sha256": control["content_sha256"], "candidate_policy_sha256": candidate["content_sha256"],
        "appended_fine_draws": 32000, "head_draws": len(head["draw_indices"])}


def select_checkpoint(run, fine_epochs):
    choices = []
    for stage, count in (("head", 2), ("finetune", fine_epochs)):
        history = pd.read_csv(run / f"training_{stage}.csv")
        if len(history) != count or not np.array_equal(history.epoch, np.arange(count)):
            raise ValueError(f"Incomplete or duplicate {stage} training epochs.")
        values = history.val_operating_score.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite selection metric.")
        index = int(np.argmax(values))
        checkpoint = run / f"best_{stage}_model.keras"
        choices.append({"stage": stage, "epoch_one_based": index + 1, "score": float(values[index]),
            "checkpoint": str(checkpoint), "sha256": file_hash(checkpoint)})
    return {"criterion": "direct-head selection specificity@95%; ties earliest stage/epoch",
        "candidates": choices, "selected": max(choices, key=lambda row: row["score"]),
        "calibration_or_scoring_used": False}


def verify_callback_policy(run, fine_epochs):
    value = read_json(run / "callback_policy.json")
    if value.get("version") != 1 or set(value.get("stages", {})) != {"head", "finetune"}:
        raise ValueError("Fresh run lacks complete callback-policy evidence.")
    for stage, plateau, early in (("head", 1, 3), ("finetune", 2, max(5, fine_epochs))):
        record = value["stages"][stage]
        expected = {"stage": stage, "monitor": "val_operating_score", "mode": "max",
            "plateau_patience": plateau, "plateau_factor": .4, "minimum_learning_rate": 1e-7,
            "early_stopping_patience": early, "budget_observer_unchanged": True}
        if record != expected:
            raise ValueError("Fresh run callback policy differs from the fixed original LR rule.")
    return value


def train_arm(output, plan, seed, arm):
    directory = output / f"seed_{seed}" / arm
    marker = directory / "training_complete.json"
    fine_epochs = 12 if arm == "candidate" else 4
    if marker.exists():
        run = Path(verify_marker(directory, marker.name)["run_dir"])
        verify_callback_policy(run, fine_epochs)
        return run
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) > 1:
        raise ValueError("Ambiguous resume run.")
    command = [sys.executable, str(ROOT / "train_budget_extension.py"), *plan["arguments"][str(seed)][arm]]
    if runs:
        command += ["--resume-run-dir", str(runs[0])]
    duration = child_run(output, f"seed{seed}_{arm}_training", command, directory / "training.log", plan)
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one completed training run.")
    run = runs[0]
    verify_callback_policy(run, fine_epochs)
    immutable_json(directory / "selection.json", select_checkpoint(run, fine_epochs))
    artifacts = [p for p in run.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".keras", ".h5"}]
    artifacts += [directory / "selection.json", directory / "training.attempts.json"]
    save_json(marker, {"completed_at": now(), "run_dir": str(run), "last_attempt_runtime_seconds": duration,
        "outputs_sha256": {str(p.relative_to(directory)): file_hash(p) for p in artifacts}})
    return run


def activate_fallback(output, plan):
    if file_hash(PROGRAM) != plan["program_intent"]["sha256"] or file_hash(FIRST / "experiment_plan.json") != plan["program_intent"]["first_plan_sha256"]:
        raise ValueError("Program or first-study plan changed.")
    verify_marker(FIRST, "study_complete.json")
    verify_marker(FIRST / "seed_42", "pair_complete.json")
    report_path = FIRST / "seed_42/report.json"
    verification_path = FIRST / "final_verification.json"
    verification = read_json(verification_path)
    if verification.get("status") != "passed" or verification.get("issues") != []:
        raise ValueError("First study must pass independent final verification before fallback activation.")
    checked = {project_path(name): sha for name, sha in verification.get("checked_sha256", {}).items()}
    for path in (FIRST / "study_complete.json", report_path):
        if checked.get(path.resolve()) != file_hash(path):
            raise ValueError("First-study verification does not bind its current completion and pilot report.")
    if read_json(report_path).get("pilot_success") is not False:
        raise ValueError("Fallback prohibited: first pilot did not fail, regardless of later repeat outcomes.")
    path = output / "fallback_activation.json"
    activated_at = read_json(path)["activated_at"] if path.exists() else now()
    value = {"activated_at": activated_at, "program_intent_sha256": file_hash(PROGRAM),
        "first_study": relative(FIRST), "first_plan_sha256": file_hash(FIRST / "experiment_plan.json"),
        "first_study_complete_sha256": file_hash(FIRST / "study_complete.json"),
        "first_pair_complete_sha256": file_hash(FIRST / "seed_42/pair_complete.json"),
        "first_final_verification_path": relative(verification_path),
        "first_final_verification_sha256": file_hash(verification_path),
        "first_report_sha256": file_hash(report_path), "first_pilot_success": False,
        "trigger": "Only completed first-pilot failure activates the single predeclared fallback."}
    immutable_json(path, value)
    return value


def inner_selection_gate(pair, record=None):
    control_path = (ORIGIN / "seed_42/control/selection.json") if record else pair / "control/selection.json"
    candidate_path = pair / "candidate/selection.json"
    control, candidate = [read_json(path)["selected"] for path in (control_path, candidate_path)]
    if not np.isfinite([control["score"], candidate["score"]]).all():
        raise ValueError("Nonfinite inner-selection score.")
    passed = candidate["score"] > control["score"] and candidate["stage"] == "finetune" and candidate["epoch_one_based"] > 4
    path = pair / "inner_selection_gate.json"
    evaluated_at = read_json(path)["evaluated_at"] if path.exists() else now()
    value = {"evaluated_at": evaluated_at, "passed": bool(passed), "control_score": control["score"],
        "candidate_score": candidate["score"], "selected_candidate_stage": candidate["stage"],
        "selected_candidate_epoch": candidate["epoch_one_based"], "control_selection_sha256": file_hash(control_path),
        "candidate_selection_sha256": file_hash(candidate_path), "calibration_or_scoring_used": False,
        "rule": "Strictly better inner specificity@95% and selected candidate fine epoch greater than4."}
    immutable_json(path, value)
    return value


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "experiment_plan.json"
    outer_started = lambda: any((FIRST / name).exists() for name in (
        "seed_42/report.json", "seed_42/candidate/calibration", "seed_42/candidate/calibration.attempts.json"))
    if not path.exists() and outer_started():
        raise ValueError("Fallback must be frozen before current candidate calibration/scored outcomes.")
    if file_hash(PROGRAM) != PROGRAM_SHA256:
        raise ValueError("Frozen two-hypothesis program intent changed.")
    program = read_json(PROGRAM)
    if program["first_study"] != relative(FIRST) or program["second_study"] != relative(OUTPUT):
        raise ValueError("Program intent names different studies.")
    if file_hash(FIRST / "experiment_plan.json") != program["first_plan_sha256"]:
        raise ValueError("First study plan changed after program declaration.")
    preflight = verify_preflight_reference(output)
    origin_data = verify_marker(ORIGIN / "data", "data_complete.json")
    for name in DATA_FILES:
        verified_copy(ORIGIN / "data" / name, output / "data" / name, origin_data["outputs_sha256"][name])
    immutable_json(output / "data/data_complete.json", {"status": "complete",
        "origin_data_complete_sha256": file_hash(ORIGIN / "data/data_complete.json"),
        "outputs_sha256": {name: file_hash(output / "data" / name) for name in DATA_FILES},
        "preparation": "Exact verified original partitions; no data or label changes.", "opened_protected_images": False})
    origin_plan = read_json(ORIGIN / "experiment_plan.json")
    for name in ("baseline_verification.json", "natural_canonical_scores.csv"):
        source = ORIGIN / "baseline" / name
        verified_copy(source, output / "baseline" / name, origin_plan["input_sha256"][relative(source)])
    frame = pd.read_csv(output / "data/base_training_manifest.csv", low_memory=False)
    fitting = frame.loc[frame.study_role.eq("fit")].copy()
    if not fitting.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Budget policy contains non-fitting original folds.")
    weights = derive_base_source_weights(fitting)
    median = pd.to_numeric(fitting.age_approx, errors="coerce").median()
    median = float(median) if np.isfinite(median) else 50.
    prefixes = {}
    for seed in SEEDS:
        control = make_policy(fitting, weights, seed=seed, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=1000, batch_size=4, metadata_age_median=median)
        candidate = make_extended_policy(fitting, weights, seed=seed, metadata_age_median=median)
        prefixes[str(seed)] = verify_budget_prefix(control, candidate)
        for arm, policy in (("control", control), ("candidate", candidate)):
            immutable_json(output / "policies" / f"{arm}_{seed}.json", policy)
    runtime = runtime_versions()
    external = make_external_record(output, fitting, runtime)
    inputs = [PROGRAM, FIRST / "experiment_plan.json", PREFLIGHT, output / "preflight_reference.json",
        output / "data/data_complete.json", output / "baseline/baseline_verification.json",
        output / "baseline/natural_canonical_scores.csv", output / "seed_42/control/external_control.json",
        ROOT / ".keras/models/efficientnetv2-b1_notop.h5"]
    inputs += [output / "data" / name for name in DATA_FILES] + sorted((output / "policies").glob("*.json"))
    bindings = {relative(item): file_hash(item) for item in inputs}
    bindings.update(external["files_sha256"])
    bindings.update(preflight["checked_sha256"])
    registered_at = read_json(path)["preregistered_at"] if path.exists() else now()
    plan = {"version": 1, "preregistered_at": registered_at,
        "program_intent": {"path": relative(PROGRAM), "sha256": PROGRAM_SHA256,
            "first_study": relative(FIRST), "first_plan_sha256": program["first_plan_sha256"]},
        "hypothesis": program["second_hypothesis"],
        "single_changed_factor": "Extend original-control fine training from four to twelve epochs, retaining its complete head and first four fine draw schedule and original LR plateau patience. Append exactly32000 fixed draws. No source-independence weights are used.",
        "fallback_trigger": program["second_trigger"],
        "inner_gate": "Each candidate must select a fine checkpoint after epoch4 AND have strictly higher inner-selection specificity@95% than its matched short control. Otherwise reject that pair without new calibration/scoring. After a passing pilot, complete both repeat training pairs even if one fails this inner gate.",
        "initialization": "Fresh ImageNet for each new run. Pilot control is the verified original seed42 run; initial variable/RNG fingerprints and metadata schemas match per pair. No warm start or continuation from a selected checkpoint.",
        "source_weights": {"control": weights, "candidate": weights}, "prefix_verification": prefixes,
        "input_sha256": bindings, "code_sha256": {name: file_hash(ROOT / name) for name in CODE}, "runtime": runtime,
        "pilot_seed": 42, "conditional_repeat_seeds": [137, 314], "maximum_new_training_runs": 5,
        "maximum_new_training_runs_across_program": 6,
        "budget_per_arm": {"control": {"head_epochs": 2, "fine_epochs": 4, "image_draws": 24000, "nominal_optimizer_updates": 1500},
            "candidate": {"head_epochs": 2, "fine_epochs": 12, "image_draws": 56000, "nominal_optimizer_updates": 3500}},
        "budget_per_run": {"head_epochs": 2, "fine_epochs": 12, "microbatches_per_epoch": 1000,
            "batch_size": 4, "accumulation": 4, "image_draws": 56000, "nominal_optimizer_updates": 3500},
        "callback_policy": {"head_plateau_patience": 1, "finetune_plateau_patience": 2, "factor": .4,
            "minimum_learning_rate": 1e-7, "head_early_stopping_patience": 3,
            "control_fine_early_stopping_patience": 5, "candidate_fine_early_stopping_patience": 12,
            "monitor": "val_operating_score", "actual_evidence": "Each fresh run saves callback_policy.json; budget observer counts full consumed batches independently of mixed-precision skips."},
        "compute_estimate": program["compute"], "process_timeout_seconds": 10800,
        "partitions": "Exact November4 fit/selection/calibration/scored groups; no split or data search.",
        "selection": "Highest direct-head selection specificity@95% across all completed head/fine epochs; ties earliest stage/epoch. Inner gate must pass before outer inference.",
        "calibration": program["calibration"], "success": program["acceptance"],
        "repeat_rule": "Only all original pilot gates authorize exactly137/314. Complete both repeated training pairs; inner rejects receive no outer inference. All other repeats use unchanged acceptance/bootstrap rules.",
        "uncertainty": "Unchanged2000 paired group bootstrap replicates, seed20261104, independent calibration/scoring resampling and threshold refitting; conditional development evidence.",
        "stopping": program["stopping"],
        "control_reuse": {"seed": 42, "reference_record": relative(output / "seed_42/control/external_control.json"),
            "reference_sha256": file_hash(output / "seed_42/control/external_control.json"), "new_training": False,
            "new_inference": False, "outcome_based_control_selection": False, "scored_cache_predates_current_threshold_freeze": True},
        "evaluation_implementation": "Unchanged statistical evaluator; candidate-to-legacy-siim alias only; no SIIM added.",
        "limitations": ["Reused development cohorts and inspected historical outcomes, not independent confirmation.",
            "Longer training is a hypothesis; falling training loss and rising selection AP do not prove undertraining.",
            "Matched draw prefix, initialization and LR rule do not guarantee bitwise-identical GPU optimization trajectories.",
            "More training epochs provide more inner-selection checkpoint opportunities; no calibration or scored labels select checkpoints.",
            "Cached pilot control is not contemporaneously retrained. Missing patient identities still limit independence.",
            "No model promotion, clinical-readiness claim, source-threshold search or further fallback is authorized by this program."],
        "test_inference": False, "independent_confirmation_eligible": False, "automatic_promotion": False,
        "arguments": {str(seed): {arm: training_arguments(output, arm, seed) for arm in ("control", "candidate")} for seed in SEEDS}}
    if not path.exists() and outer_started():
        raise ValueError("First-study outcomes appeared before fallback freeze; refusing retrospective registration.")
    immutable_json(path, plan)
    for name in CODE:
        verified_copy(ROOT / name, output / "code_snapshot" / name, plan["code_sha256"][name])
    return plan


def external_control(output, plan):
    path = output / "seed_42/control/external_control.json"
    if file_hash(path) != plan["control_reuse"]["reference_sha256"]:
        raise ValueError("Frozen external control record changed.")
    record = read_json(path)
    verify_external_record(record)
    return record


def combine_scores(output, seed, role, record=None):
    manifest_name = "calibration" if role == "calibration" else "scored"
    expected = lesion_metadata(pd.read_csv(output / "data" / f"{manifest_name}_manifest.csv", low_memory=False))
    frame = expected[KEYS + ["diagnosis", "image_count"]].copy()
    for arm in ARMS:
        if arm == "natural_reference":
            path = output / "baseline/natural_canonical_scores.csv"
        elif seed == 42 and arm == "control":
            if record is None:
                raise ValueError("Pilot control predictions require the frozen external reference.")
            verify_external_record(record)
            path = project_path(record["predictions"][role]["path"], ORIGIN / "seed_42/control")
        else:
            path = output / f"seed_{seed}" / arm / role / "predictions.csv"
        predictions = pd.read_csv(path)
        frame = frame.merge(predictions[KEYS + ["direct_probability"]].rename(columns={"direct_probability": arm}),
            on=KEYS, how="left", validate="one_to_one")
        if frame[arm].isna().any() or (arm != "natural_reference" and len(predictions) != len(expected)):
            raise ValueError(f"Prediction identities disagree for {arm}/{role}.")
    return frame


def freeze_policy(pair, manifest, thresholds, record=None):
    path = pair / "frozen_operating_policy.json"
    if record is not None and thresholds["control"] != record["historical_frozen_policy"]["control_threshold"]:
        raise ValueError("Recomputed control threshold differs from its frozen historical policy.")
    frozen_at = read_json(path)["frozen_at"] if path.exists() else now()
    value = {"target": .975, "thresholds": thresholds, "frozen_at": frozen_at,
        "calibration_manifest_sha256": file_hash(manifest), "score": "canonical direct-head probability",
        "scored_labels_used": False, "reused_control_scoring_predates_this_policy": record is not None,
        "chronology_scope": "Freeze precedes all fresh scored inference. Seed42 control scored cache was generated previously and is explicitly reused."}
    immutable_json(path, value)
    return value


def run_pair(output, plan, seed):
    check_frozen(plan)
    pair = output / f"seed_{seed}"
    record = external_control(output, plan) if seed == 42 else None
    if (pair / "pair_complete.json").exists():
        verify_marker(pair, "pair_complete.json")
        return read_json(pair / "report.json")
    runs = {"control": project_path(record["run_dir"], ORIGIN) if record else train_arm(output, plan, seed, "control"),
            "candidate": train_arm(output, plan, seed, "candidate")}
    initial = [read_json(run / "model_initialization.json") for run in runs.values()]
    schemas = [read_json(run / "metadata_schema.json") for run in runs.values()]
    if initial[0] != initial[1] or schemas[0] != schemas[1]:
        raise ValueError("Matched initialization or unknown-metadata schema differs.")
    immutable_json(pair / "matched_initialization.json", {"identical": True, "initialization": initial[0],
        "metadata_schema_sha256": file_hash(runs["control"] / "metadata_schema.json"), "control_is_external": record is not None})
    fresh_arms = ("candidate",) if record else ("control", "candidate")
    gate = inner_selection_gate(pair, record)
    if not gate["passed"]:
        if any((pair / arm / role).exists() for arm in fresh_arms for role in ("calibration", "scoring")):
            raise ValueError("An inner-rejected pair already has outer inference artifacts.")
        report = {"seed": seed, "plan_fingerprint": fingerprint(plan), "pilot_success": False,
            "inner_selection_gate_passed": False, "outer_evaluation_skipped": True,
            "reason": "Selected candidate did not improve inner specificity with a checkpoint after fine epoch4.",
            "selection_gate": gate, "comparisons": {}, "control_reuse": {"external": record is not None,
                "new_training": record is None, "new_inference": False,
                "scored_cache_predates_current_threshold_freeze": record is not None}}
        save_json(pair / "report.json", report)
        names = ["report.json", "inner_selection_gate.json", "matched_initialization.json"]
        names += [f"{arm}/{name}" for arm in fresh_arms for name in ("selection.json", "training_complete.json")]
        if record:
            names.append("control/external_control.json")
        save_json(pair / "pair_complete.json", {"completed_at": now(), "seed": seed,
            "inner_selection_gate_passed": False, "outer_evaluation_skipped": True,
            "outputs_sha256": {name: file_hash(pair / name) for name in names},
            "external_input_hashes_bound_by_plan": record is not None})
        return report
    for role in ("calibration", "scoring"):
        for arm in fresh_arms:
            run = runs[arm]
            destination = pair / arm / role
            selected = read_json(pair / arm / "selection.json")["selected"]
            manifest = output / "data" / ("calibration_manifest.csv" if role == "calibration" else "scored_manifest.csv")
            if role == "scoring":
                previous.bind_scoring_policy(pair, arm)
            if (destination / "inference_complete.json").exists():
                legacy.verify_inference(destination, run, manifest, selected)
                continue
            command = [sys.executable, str(ROOT / "evaluate_siim_diversity_gpu.py"), "--model", selected["checkpoint"],
                "--expected-model-sha256", selected["sha256"], "--run-dir", str(run), "--manifest", str(manifest),
                "--output", str(destination), "--seed", str(seed)]
            child_run(output, f"seed{seed}_{arm}_{role}", command, pair / arm / f"{role}.log", plan)
            legacy.verify_inference(destination, run, manifest, selected)
        if role == "calibration":
            calibration = combine_scores(output, seed, role, record)
            thresholds = {arm: fit_recall_threshold(calibration.target, calibration[arm], .975) for arm in ARMS}
            freeze_policy(pair, output / "data/calibration_manifest.csv", thresholds, record)
    if record:
        verify_external_record(record)
    scoring = combine_scores(output, seed, "scoring", record)
    report, decisions = evaluate_candidate(calibration, scoring)
    if report["thresholds"] != read_json(pair / "frozen_operating_policy.json")["thresholds"]:
        raise ValueError("Evaluation changed frozen thresholds.")
    report.update({"seed": seed, "plan_fingerprint": fingerprint(plan),
        "inner_selection_gate_passed": True, "outer_evaluation_skipped": False, "selection_gate": gate,
        "control_reuse": {"external": record is not None, "new_training": record is None, "new_inference": record is None,
            "scored_cache_predates_current_threshold_freeze": record is not None},
        "hypothesis": "Prefix-preserving original-control budget extension from2+4to2+12 with fixed original LR policy."})
    save_json(pair / "report.json", report)
    save_csv(calibration, pair / "calibration_scores.csv")
    save_csv(scoring, pair / "scoring_scores.csv")
    save_csv(decisions, pair / "scored_decisions.csv")
    names = ["report.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv",
        "frozen_operating_policy.json", "matched_initialization.json", "inner_selection_gate.json"]
    names += [f"{arm}/{name}" for arm in fresh_arms for name in ("selection.json", "training_complete.json",
        "calibration/inference_complete.json", "scoring/inference_complete.json", "calibration.attempts.json",
        "scoring.attempts.json", "scoring_policy_binding.json")]
    if record:
        names.append("control/external_control.json")
    save_json(pair / "pair_complete.json", {"completed_at": now(), "seed": seed,
        "outputs_sha256": {name: file_hash(pair / name) for name in names},
        "external_input_hashes_bound_by_plan": record is not None})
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
            check_frozen(plan)
            activate_fallback(output, plan)
            if (output / "study_complete.json").exists():
                check_frozen(plan)
                external_control(output, plan)
                verify_marker(output, "study_complete.json")
                print("Bounded budget-extension study already complete.", flush=True)
                return
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]["pilot_success"]:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
                if any(report["outer_evaluation_skipped"] for report in reports.values()):
                    decision = {"accepted": False, "reason": "A predeclared repeat failed the inner-selection gate; both repeat training pairs completed, and rejected pairs received no outer inference."}
                else:
                    decision = summarize_repeats(reports)
            else:
                reason = ("Pilot failed the preregistered training-only inner-selection gate; no new calibration/scoring or repeat training was run."
                    if reports[42]["outer_evaluation_skipped"] else "Pilot failed an original scored primary gate; conditional repeat seeds not run.")
                decision = {"accepted": False, "reason": reason,
                    "comparisons": reports[42]["comparisons"]}
            save_json(output / "study_result.json", {"decision": decision, "completed_seeds": list(reports),
                "unattempted_seeds": [seed for seed in SEEDS if seed not in reports], "external_control_seed": 42,
                "unscored_seeds": [seed for seed, report in reports.items() if report["outer_evaluation_skipped"]],
                "independent_confirmation": False, "automatic_promotion": False,
                "last_driver_runtime_seconds": time.monotonic() - started})
            names = ["experiment_plan.json", "study_result.json", "preflight_reference.json", "data/data_complete.json",
                "fallback_activation.json", "seed_42/control/external_control.json"]
            names += [f"seed_{seed}/pair_complete.json" for seed in reports] + [f"code_snapshot/{name}" for name in CODE]
            save_json(output / "study_complete.json", {"status": "complete", "completed_at": now(),
                "outputs_sha256": {name: file_hash(output / name) for name in names},
                "external_inputs": "Historical control leaves retain original paths and are SHA-bound in experiment_plan.json."})
            save_json(output / "status.json", {"status": "complete", "updated_at": now(), "completed_seeds": list(reports)})
            print(json.dumps(read_json(output / "study_result.json"), indent=2), flush=True)
        except BaseException as error:
            save_json(output / "status.json", {"status": "failed", "updated_at": now(), "error": str(error)})
            raise


if __name__ == "__main__":
    main()
