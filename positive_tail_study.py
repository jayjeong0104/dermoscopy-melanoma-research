"""One bounded fitting-OOF-guided positive-group exposure comparison."""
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
import positive_tail_sampling as tail_sampling
from foundation_common import KEYS, ROOT, fingerprint, lesion_metadata, runtime_path, save_json
import controlled_error_study as previous
import run_siim_diversity_study as legacy
from siim_diversity_evaluation import summarize_repeats

OUTPUT = ROOT / "artifacts/positive_tail_20261106"
ORIGIN = ROOT / "artifacts/training_error_study_20261104"
PREFLIGHT = ROOT / "artifacts/source_allocation_20261106/preflight_verification.json"
ARMS = ("control", "candidate", "natural_reference")
SEEDS = (42, 137, 314)
CODE = tuple(dict.fromkeys((*previous.CODE, "positive_tail_study.py", "test_positive_tail_study.py",
    "launch_positive_tail_study.sh", "train_positive_tail.py", "positive_tail_sampling.py",
    "test_positive_tail_sampling.py", "positive_tail_audit.py", "test_positive_tail_audit.py",
    "source_allocation_audit.py", "source_independence_audit.py", "write_source_allocation_report.py",
    "verify_positive_tail_study.py", "test_verify_positive_tail_study.py", "verify_source_allocation_study.py",
    "write_positive_tail_report.py", "test_write_positive_tail_report.py",
    "preflight_source_allocation_20261106.py", "verify_controlled_error_study.py", "check_positive_tail_software.py")))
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
    return previous.training_arguments(output, arm, seed)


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


def verify_training_audit_evidence(audit, marker):
    expected_flags = {"model_outputs_read": True, "historical_fitting_oof_predictions_read": True,
        "selection_calibration_or_scoring_predictions_read": False, "input_images_read": False,
        "training_launched": False}
    if any(marker.get(key) is not value for key, value in expected_flags.items()):
        raise ValueError("Positive-tail audit prediction access is not fitting-OOF only.")
    references = audit.get("inputs_sha256", {})
    if references != marker.get("inputs_sha256"):
        raise ValueError("Audit external evidence maps disagree.")
    origin_audit = ORIGIN / "audit"
    allowed = {ORIGIN / "data/base_training_manifest.csv", origin_audit / "audit_complete.json",
        ORIGIN / "final_verification.json", origin_audit / "oof_predictions.csv",
        origin_audit / "audited_lesions.csv", origin_audit / "audit_report.json", origin_audit / "audit_plan.json",
        origin_audit / "fit_manifest.csv", origin_audit / "oof_evidence.json"}
    allowed.update(origin_audit / f"fold_{fold}" / name for fold in (0, 1) for name in (
        "train_manifest.csv", "selection_manifest.csv", "oof_manifest.csv", "training_complete.json", "oof/inference_complete.json"))
    normalized = {project_path(name): expected for name, expected in references.items()}
    if set(normalized) != {path.resolve() for path in allowed} or len(normalized) != len(references):
        raise ValueError("Audit external evidence scope differs from the declared fitting inputs.")
    verification_path = ORIGIN / "final_verification.json"
    verification = read_json(verification_path)
    if verification.get("status") != "passed" or verification.get("issues") != []:
        raise ValueError("Original fitting-OOF study has not passed independent verification.")
    historical = {project_path(name): sha for name, sha in verification.get("checked_sha256", {}).items()}
    evidence_path = (origin_audit / "oof_evidence.json").resolve()
    if historical.get(evidence_path) != file_hash(evidence_path):
        raise ValueError("Original OOF parent evidence is not independently bound.")
    evidence = read_json(evidence_path)
    if len(evidence.get("folds", [])) != 2 or {spec["fold"] for spec in evidence["folds"]} != {0, 1}:
        raise ValueError("Original OOF completion proof has different folds.")
    transitive = {}
    for spec in evidence["folds"]:
        expected_training = (origin_audit / f"fold_{spec['fold']}/training_complete.json").resolve()
        named = local_path(spec["training_complete_path"])
        named = named if named.is_absolute() else origin_audit / named
        if named.resolve() != expected_training:
            raise ValueError("OOF completion proof names an unexpected training artifact.")
        transitive[expected_training] = spec["training_complete_sha256"]
        transitive[(origin_audit / f"fold_{spec['fold']}/oof/inference_complete.json").resolve()] = spec["oof_inference_complete_sha256"]
    for path, expected in normalized.items():
        if file_hash(path) != expected:
            raise ValueError(f"Audit external evidence changed: {path.name}")
        if path != verification_path.resolve() and historical.get(path) != expected and transitive.get(path) != expected:
            raise ValueError("OOF evidence differs from its original independent verification binding.")
    return {relative(path): expected for path, expected in normalized.items()}


def verify_positive_schedule(frame, control, candidate):
    canonical = canonical_frame(frame)
    if control["version"] != 1 or candidate["version"] != 4 or candidate["base_policy_content_sha256"] != control["content_sha256"]:
        raise ValueError("Positive-tail comparison requires the exact original V1 and audited V4 policy.")
    for key in ("metadata_sha256", "metadata_age_median", "source_probabilities_given_class", "positive_fraction"):
        if candidate[key] != control[key]:
            raise ValueError("Positive-tail policy changed source/class or fitting metadata.")
    p0, p1 = [np.asarray([row["expected_probability"] for row in policy["images"]]) for policy in (control, candidate)]
    identities = canonical[["source", "image_id"]].to_dict("records")
    for policy in (control, candidate):
        if [{key: row[key] for key in ("source", "image_id")} for row in policy["images"]] != identities:
            raise ValueError("Sampling probability identities differ from canonical fitting rows.")
    target, source = canonical.target.to_numpy(), canonical.source.to_numpy()
    if not np.array_equal(p0[target == 0], p1[target == 0]):
        raise ValueError("Expected negative probabilities changed.")
    positive = canonical.loc[canonical.target.eq(1)]
    if (positive.groupby(["source", "split_group_id"]).patient_unit.nunique().ne(1).any()
            or positive.groupby(["source", "patient_unit"]).split_group_id.nunique().ne(1).any()):
        raise ValueError("Positive group and original patient-unit identities are not equivalent.")
    weights = pd.DataFrame(candidate["positive_group_weights"])
    keys = ["source", "split_group_id"]
    expected_groups = positive[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    weights = weights.sort_values(keys).reset_index(drop=True)
    if not weights[keys].equals(expected_groups) or not weights.group_weight.isin([1, 2]).all() or not weights.group_weight.eq(2).any():
        raise ValueError("Positive group weights are incomplete, unsupported, or empty.")
    ratios = []
    for name, group_weights in weights.groupby("source"):
        if group_weights.group_weight.eq(2).sum() > .2 * len(group_weights):
            raise ValueError("Positive group weighting exceeds the source cap.")
        for row in group_weights.itertuples():
            indices = positive.index[positive.source.eq(name) & positive.split_group_id.eq(row.split_group_id)]
            multiplier = row.group_weight * len(group_weights) / group_weights.group_weight.sum()
            ratios.append(float(multiplier))
            if not np.allclose(p1[indices], p0[indices] * multiplier, rtol=0, atol=1e-15):
                raise ValueError("Positive weighting changes conditional lesion/photo exposure.")
    stages = {}
    for stage, epochs in (("head", 2), ("finetune", 4)):
        a, b = control["stages"][stage], candidate["stages"][stage]
        if any(a[key] != b[key] for key in ("epochs", "steps_per_epoch", "batch_size", "seed")) or a["epochs"] != epochs:
            raise ValueError("Positive-tail stage budget or base seed changed.")
        old, new = [np.asarray(spec["draw_indices"], dtype="int64") for spec in (a, b)]
        if len(old) != len(new) or (new < 0).any() or (new >= len(canonical)).any():
            raise ValueError("Positive-tail stage has invalid or incomplete draws.")
        negative = target[old] == 0
        if not np.array_equal(old[negative], new[negative]):
            raise ValueError("Positive-tail intervention changed an original negative draw.")
        if not np.array_equal(target[old], target[new]) or not np.array_equal(source[old], source[new]):
            raise ValueError("Positive-tail intervention changed source/class positions.")
        stages[stage] = {"draws": len(old), "negative_draws": int(negative.sum()),
            "negative_draws_and_positions_identical": True, "source_class_positions_identical": True,
            "changed_positive_positions": int(np.sum(old[~negative] != new[~negative]))}
    return {"stages": stages, "expected_negative_probabilities_identical": True,
        "conditional_positive_lesion_photo_probabilities_unchanged": True,
        "maximum_expected_positive_group_exposure_ratio": max(ratios),
        "base_policy_content_sha256": control["content_sha256"]}


def verify_null_schedule(control, null_policy):
    for stage in ("head", "finetune"):
        if control["stages"][stage]["draw_indices"] != null_policy["stages"][stage]["draw_indices"]:
            raise ValueError("Unit positive weights do not reproduce the original complete draw schedule.")
    return True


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


def train_arm(output, plan, seed, arm):
    directory = output / f"seed_{seed}" / arm
    marker = directory / "training_complete.json"
    fine_epochs = 4
    if marker.exists():
        run = Path(verify_marker(directory, marker.name)["run_dir"])
        return run
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) > 1:
        raise ValueError("Ambiguous resume run.")
    command = [sys.executable, str(ROOT / "train_positive_tail.py"), *plan["arguments"][str(seed)][arm]]
    if runs:
        command += ["--resume-run-dir", str(runs[0])]
    duration = child_run(output, f"seed{seed}_{arm}_training", command, directory / "training.log", plan)
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one completed training run.")
    run = runs[0]
    immutable_json(directory / "selection.json", select_checkpoint(run, fine_epochs))
    artifacts = [p for p in run.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".keras", ".h5"}]
    artifacts += [directory / "selection.json", directory / "training.attempts.json"]
    save_json(marker, {"completed_at": now(), "run_dir": str(run), "last_attempt_runtime_seconds": duration,
        "outputs_sha256": {str(p.relative_to(directory)): file_hash(p) for p in artifacts}})
    return run


def inner_selection_gate(pair, record=None):
    control_path = (ORIGIN / "seed_42/control/selection.json") if record else pair / "control/selection.json"
    candidate_path = pair / "candidate/selection.json"
    control, candidate = [read_json(path)["selected"] for path in (control_path, candidate_path)]
    if not np.isfinite([control["score"], candidate["score"]]).all():
        raise ValueError("Nonfinite inner-selection score.")
    passed = candidate["score"] > control["score"]
    path = pair / "inner_selection_gate.json"
    evaluated_at = read_json(path)["evaluated_at"] if path.exists() else now()
    value = {"evaluated_at": evaluated_at, "passed": bool(passed), "control_score": control["score"],
        "candidate_score": candidate["score"], "selected_candidate_stage": candidate["stage"],
        "selected_candidate_epoch": candidate["epoch_one_based"], "control_selection_sha256": file_hash(control_path),
        "candidate_selection_sha256": file_hash(candidate_path), "calibration_or_scoring_used": False,
        "rule": "Strictly better inner specificity at95% melanoma sensitivity than the matched control."}
    immutable_json(path, value)
    return value


def verify_software_evidence(output):
    path = output / "software_verification.json"
    evidence = read_json(path)
    checks = evidence.get("checks", [])
    if not checks or any(check.get("passed") is not True or not isinstance(check.get("tests"), int) or check["tests"] <= 0 for check in checks):
        raise ValueError("Passed software checks are required before freezing.")
    required = {"positive_tail_study.py", "train_positive_tail.py", "positive_tail_sampling.py",
        "positive_tail_audit.py", "verify_positive_tail_study.py", "check_positive_tail_software.py"}
    if not required <= set(evidence.get("pretraining_source_sha256", {})):
        raise ValueError("Software evidence lacks the study's critical source files.")
    for key in ("pretraining_source_sha256", "reporting_source_sha256"):
        if not evidence.get(key):
            raise ValueError("Software evidence lacks current source bindings.")
        for name, expected in evidence[key].items():
            if file_hash(project_path(name)) != expected:
                raise ValueError("Software source changed after the successful checks.")
    bindings = {relative(path): file_hash(path)}
    def checked_file(name, expected):
        item = (output / name).resolve()
        if not item.is_relative_to(output.resolve()) or file_hash(item) != expected:
            raise ValueError("Software evidence file changed or escaped the study directory.")
        bindings[relative(item)] = expected
        return item
    logs = evidence.get("logs_sha256", {})
    if not logs or any(check.get("log") not in logs for check in checks):
        raise ValueError("Software checks omit their successful logs.")
    for name, expected in logs.items():
        checked_file(name, expected)
    attempts = evidence.get("attempt_records_sha256", {})
    if not attempts:
        raise ValueError("Software evidence omits preserved attempt records.")
    successful_name = f"software_attempts/attempt_{evidence.get('attempt')}.json"
    if successful_name not in attempts:
        raise ValueError("Software evidence omits its successful attempt record.")
    for name, expected in attempts.items():
        attempt = read_json(checked_file(name, expected))
        if name == successful_name and attempt != {key: value for key, value in evidence.items() if key != "attempt_records_sha256"}:
            raise ValueError("Successful software attempt and final evidence disagree.")
        for log_name, log_hash in attempt.get("logs_sha256", {}).items():
            checked_file(log_name, log_hash)
    return bindings


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    software_inputs = verify_software_evidence(output)
    preflight = verify_preflight_reference(output)
    audit_marker = verify_marker(output / "audit", "audit_complete.json")
    audit = read_json(output / "audit/audit.json")
    if audit_marker.get("status") != "complete_training_metadata_audit":
        raise ValueError("Positive-tail fitting-only audit is not complete.")
    if (audit.get("training_only") is not True or audit.get("scored_or_calibration_data_used") is not False
            or not audit.get("guards") or any(value is not True for value in audit["guards"].values())):
        raise ValueError("Positive-tail audit lacks passing fitting-only guards.")
    if any(audit.get("rule", {}).get(key) != value for key, value in {
            "epsilon": 1e-7, "fraction": .2, "selected_weight": 2, "other_weight": 1, "negative_weight": 1}.items()):
        raise ValueError("Positive-tail audit changed the fixed hardness or weighting rule.")
    if (file_hash(project_path(audit["input"]["path"])) != audit["input"]["sha256"]
            or audit_marker["input_sha256"] != audit["input"]["sha256"]):
        raise ValueError("Positive-tail audit input bytes changed.")
    for name, expected in audit["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError("Positive-tail audit source changed before freezing.")
    audit_inputs = verify_training_audit_evidence(audit, audit_marker)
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
    if file_hash(output / "data/base_training_manifest.csv") != audit_marker["input_sha256"]:
        raise ValueError("Audit used a different original training manifest.")
    fitting = frame.loc[frame.study_role.eq("fit")].copy()
    if not fitting.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Positive-tail policy contains non-fitting original folds.")
    metadata_hash = digest(canonical_frame(fitting)[list(METADATA_COLUMNS)].to_dict("records"))
    if metadata_hash != audit_marker["fitting_metadata_sha256"] or metadata_hash != audit["fitting_metadata_sha256"]:
        raise ValueError("Audited fitting metadata identity differs.")
    weights = derive_base_source_weights(fitting)
    for arm in ("control", "candidate"):
        if audit[f"{arm}_source_weights"] != weights or read_json(output / "audit" / f"{arm}_source_weights.json") != weights:
            raise ValueError("Positive-tail audit source weights differ from the original control distribution.")
    group_weights_path = output / "audit/positive_group_weights.csv"
    group_weights = pd.read_csv(group_weights_path)
    median = pd.to_numeric(fitting.age_approx, errors="coerce").median()
    median = float(median) if np.isfinite(median) else 50.
    schedule_proofs = {}
    for seed in SEEDS:
        control = make_policy(fitting, weights, seed=seed, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=1000, batch_size=4, metadata_age_median=median)
        candidate = tail_sampling.make_policy(fitting, weights, seed=seed, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=1000, batch_size=4, metadata_age_median=median, positive_group_weights=group_weights)
        schedule_proofs[str(seed)] = verify_positive_schedule(fitting, control, candidate)
        null_weights = group_weights.copy()
        null_weights["group_weight"] = 1
        if "weight" in null_weights:
            null_weights["weight"] = 1
        null_policy = tail_sampling.make_policy(fitting, weights, seed=seed, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=1000, batch_size=4, metadata_age_median=median, positive_group_weights=null_weights)
        schedule_proofs[str(seed)]["unit_weights_reproduce_complete_control_schedule"] = verify_null_schedule(control, null_policy)
        for arm, policy in (("control", control), ("candidate", candidate)):
            immutable_json(output / "policies" / f"{arm}_{seed}.json", policy)
    runtime = runtime_versions()
    external = make_external_record(output, fitting, runtime)
    inputs = [PREFLIGHT, output / "preflight_reference.json", output / "audit/audit_complete.json",
        output / "data/data_complete.json", output / "baseline/baseline_verification.json",
        output / "baseline/natural_canonical_scores.csv", output / "seed_42/control/external_control.json",
        ROOT / ".keras/models/efficientnetv2-b1_notop.h5"]
    inputs += [output / "audit" / name for name in audit_marker["outputs_sha256"]]
    inputs += [output / "data" / name for name in DATA_FILES] + sorted((output / "policies").glob("*.json"))
    historical = {}
    for name in ("siim_diversity_20261104", "training_error_study_20261104", "source_allocation_20261106",
            "source_independence_20261106", "budget_extension_20261106"):
        prior = ROOT / "artifacts" / name
        verify_marker(prior, "study_complete.json")
        result = read_json(prior / "study_result.json")
        if result["decision"].get("accepted") is not False:
            raise ValueError("Prior-experiment exclusion assumptions changed.")
        historical[name] = {"accepted": False, "reason": result["decision"]["reason"],
            "study_complete_sha256": file_hash(prior / "study_complete.json"),
            "study_result_sha256": file_hash(prior / "study_result.json")}
        inputs += [prior / "study_complete.json", prior / "study_result.json"]
    bindings = {relative(item): file_hash(item) for item in inputs}
    bindings.update(software_inputs)
    bindings.update(audit_inputs)
    bindings.update(external["files_sha256"])
    bindings.update(preflight["checked_sha256"])
    path = output / "experiment_plan.json"
    registered_at = read_json(path)["preregistered_at"] if path.exists() else now()
    plan = {"version": 1, "preregistered_at": registered_at,
        "hypothesis": "Redistributing fixed melanoma exposure toward groups containing difficult melanomas in fitting-only OOF predictions may improve high-sensitivity discrimination while preserving negative and source/class exposure.",
        "single_changed_factor": "Change only positive-group draw probabilities: hardest floor20% per source and OOF fold get weight2, all other positive groups weight1. Use original stage seeds and random draw procedure; unit weights reproduce the complete control schedule. Preserve each source/class position and every negative draw exactly; conditional lesion and photo probabilities stay uniform.",
        "weight_rule": "For each existing positive split_group_id within source and OOF fold, average -log(clipped direct OOF probability) over its positive recorded-lesion IDs. Rank descending mean BCE, ties by group ID. Select floor(0.20*positive group count) independently in each source/fold. No calibration/scored outcomes choose weights.",
        "audited_rule": audit["rule"],
        "audit": "Original fitting-pool OOF image-model predictions only; all prior development results were already inspected before choosing this hypothesis. The missed-positive pattern occurs across sources and folds, but each group has one OOF model prediction. Both-head low scores motivate a test, not proof of underexposure or label correctness.",
        "prior_completed_experiments": historical,
        "prior_exclusions": "Do not repeat failed SIIM addition, benign hard-negative weighting, source-mass reallocation, source/class independence, or extended budget. This study differs by targeting positive groups while fixing the entire negative draw schedule. Historical focal-loss and frozen-classifier studies do not justify a concurrent loss or architecture change.",
        "inner_gate": "Every candidate must strictly improve matched-control inner-selection specificity at95% sensitivity before any new calibration/scoring. Otherwise finish the pair as a training-only rejection. After a fully passing pilot, complete both repeat training pairs and skip outer inference individually for inner rejects.",
        "initialization": "Fresh ImageNet for all new runs; pilot control is explicitly reused verified seed42 computation. Initial variable/RNG fingerprints and unknown-metadata schema must match per pair. No project warm starts.",
        "source_weights": {"control": weights, "candidate": weights}, "schedule_proofs": schedule_proofs,
        "positive_group_weights_sha256": file_hash(group_weights_path), "input_sha256": bindings,
        "code_sha256": {name: file_hash(ROOT / name) for name in CODE}, "runtime": runtime,
        "pilot_seed": 42, "conditional_repeat_seeds": [137, 314], "maximum_new_training_runs": 5,
        "budget_per_run": {"head_epochs": 2, "fine_epochs": 4, "microbatches_per_epoch": 1000,
            "batch_size": 4, "accumulation": 4, "image_draws": 24000, "nominal_optimizer_updates": 1500},
        "training_implementation": "New wrapper substitutes strict V1/V4 sampler; original train_multitask model, compile, losses, augmentation, callbacks and optimizer are unchanged. V1 control sampler delegates unchanged.",
        "compute_estimate": "Local GTX1650 pilot approximately40–45minutes including inference if inner gate passes. Conditional matched repeat pairs approximately75–90minutes each. Five new training runs maximum; no paid services.",
        "process_timeout_seconds": 10800,
        "partitions": "Exact November4 original-train80%fit/20%selection and original-validation50%calibration/50%scoring groups. No split search or protected test/HIBA/external inference.",
        "selection": "Best direct-head inner specificity@95% across completed head/fine epochs, ties earliest stage/epoch; strict improvement gate before new outer inference.",
        "calibration": "Fixed97.5% empirical melanoma sensitivity from calibration labels only. Retain verified historical control threshold; freeze new policy before candidate scoring. No scored-label adjustment.",
        "success": "Against BOTH matched control and natural reference: >=20% fewerFP, >=95% sensitivity, no extra totalFN, higher accuracy/balancedaccuracy. Each-source sensitivity loss<=3pp AND extraFN<=1; specificity loss<=3pp.",
        "repeat_rule": "Only all original pilot gates authorize exactly137/314. Finish both repeat training pairs. Any inner rejection rejects the study without scoring that pair; otherwise unchanged across-seed acceptance and bootstrap rules apply.",
        "uncertainty": "Unchanged2000 paired group-bootstrap replicates, seed20261104; independent calibration/scoring resampling and threshold refitting. Conditional on fitted models and reused development evidence.",
        "stopping": "One candidate and pilot. Stop on any failed inner or original outer pilot gate. If pilot passes all gates, finish exactly two matched repeat pairs and then stop. No fallback, additional weighting strength, budget, loss, threshold, architecture, or seed search.",
        "control_reuse": {"seed": 42, "reference_record": relative(output / "seed_42/control/external_control.json"),
            "reference_sha256": file_hash(output / "seed_42/control/external_control.json"), "new_training": False,
            "new_inference": False, "outcome_based_control_selection": False, "scored_cache_predates_current_threshold_freeze": True},
        "evaluation_implementation": "Unchanged statistical evaluator; candidate-to-legacy-siim alias only, no SIIM images added.",
        "limitations": ["Reused development cohorts and adaptive hypothesis history; no independent confirmation or clinical-readiness claim.",
            "Hard positive groups may include ambiguous labels or outliers; the bounded reweighting is not label validation.",
            "Known patients remain grouped; absent identifiers and DERM image-based lesion proxies limit biological independence claims.",
            "Expected positive group exposure changes by at most twofold relative to control; realized sampling counts are stochastic and are not a twofold hard cap.",
            "Cached pilot control is not contemporaneously retrained. The natural reference has a longer budget and historical validation-based selection.",
            "No checkpoint release, replacement, publication or automatic promotion."],
        "test_inference": False, "independent_confirmation_eligible": False, "automatic_promotion": False,
        "arguments": {str(seed): {arm: training_arguments(output, arm, seed) for arm in ("control", "candidate")} for seed in SEEDS}}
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
            "reason": "Selected candidate did not strictly improve matched-control inner specificity at95% sensitivity.",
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
        "hypothesis": "Capped fitting-OOF-guided positive-group exposure with unchanged negative draws and all source/class quotas."})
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
            if (output / "study_complete.json").exists():
                check_frozen(plan)
                external_control(output, plan)
                verify_marker(output, "study_complete.json")
                print("Bounded positive-tail study already complete.", flush=True)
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
                "audit/audit_complete.json", "seed_42/control/external_control.json"]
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
