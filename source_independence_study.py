"""One bounded source/class-independence comparison with a verified cached control."""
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
from foundation_common import KEYS, ROOT, fingerprint, lesion_metadata, runtime_path, save_json
import controlled_error_study as previous
import run_siim_diversity_study as legacy
from siim_diversity_evaluation import summarize_repeats

OUTPUT = ROOT / "artifacts/source_independence_20261106"
ORIGIN = ROOT / "artifacts/training_error_study_20261104"
PREFLIGHT = ROOT / "artifacts/source_allocation_20261106/preflight_verification.json"
ARMS = ("control", "candidate", "natural_reference")
SEEDS = (42, 137, 314)
CODE = tuple(dict.fromkeys((*previous.CODE, "source_independence_study.py", "test_source_independence_study.py",
    "launch_source_independence_study.sh", "source_independence_audit.py", "test_source_independence_audit.py",
    "source_allocation_audit.py", "preflight_source_allocation_20261106.py", "verify_controlled_error_study.py")))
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


def derive_class_independent_source_weights(frame):
    if not frame.study_role.eq("fit").all() or not frame.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Source independence may use only the frozen fitting pool.")
    original = derive_base_source_weights(frame)
    if set(original["0"]) != set(original["1"]):
        raise ValueError("Both fitting classes must occur in every source.")
    marginal = {source: .75 * original["0"][source] + .25 * original["1"][source]
        for source in sorted(original["0"])}
    return {"0": marginal.copy(), "1": marginal.copy()}


def verify_realized_source_rounding(frame, control, candidate):
    canonical = canonical_frame(frame)
    rows = []
    for stage in ("head", "finetune"):
        before, after = [canonical.iloc[policy["stages"][stage]["draw_indices"]]
            for policy in (control, candidate)]
        if len(before) != len(after) or int(before.target.sum()) != int(after.target.sum()):
            raise ValueError("Source independence changed the stage budget or total class exposure.")
        before_counts, after_counts = before.source.value_counts(), after.source.value_counts()
        for source in sorted(canonical.source.unique()):
            difference = int(after_counts.get(source, 0) - before_counts.get(source, 0))
            if abs(difference) > 1:
                raise ValueError("Source independence exceeds the one-draw source rounding limit.")
            rows.append({"stage": stage, "source": source,
                "control_draws": int(before_counts.get(source, 0)),
                "candidate_draws": int(after_counts.get(source, 0)), "difference": difference})
    return rows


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


def verify_training_audit_evidence(audit, marker):
    expected_flags = {"model_outputs_read": True, "historical_fitting_oof_predictions_read": True,
        "selection_calibration_or_scoring_predictions_read": False, "input_images_read": False,
        "training_launched": False}
    if any(marker.get(key) is not value for key, value in expected_flags.items()):
        raise ValueError("Source-independence audit prediction access is not fitting-OOF only.")
    references = audit.get("inputs_sha256", {})
    if references != marker.get("inputs_sha256"):
        raise ValueError("Audit external evidence maps disagree.")
    audit_origin = ORIGIN / "audit"
    allowed = {ORIGIN / "data/base_training_manifest.csv", audit_origin / "audit_complete.json",
        audit_origin / "oof_predictions.csv", audit_origin / "audited_lesions.csv", audit_origin / "audit_report.json"}
    normalized = {project_path(name): expected for name, expected in references.items()}
    if set(normalized) != {path.resolve() for path in allowed} or len(normalized) != len(references):
        raise ValueError("Audit external evidence scope differs from the declared fitting inputs.")
    old_marker = read_json(audit_origin / "audit_complete.json")
    historical = {**old_marker["input_sha256"], **old_marker["outputs_sha256"]}
    for path, expected in normalized.items():
        if file_hash(path) != expected:
            raise ValueError(f"Audit external evidence changed: {path.name}")
        if path.parent == audit_origin.resolve() and path.name != "audit_complete.json" and historical.get(path.name) != expected:
            raise ValueError("OOF evidence differs from its original completion binding.")
    return {relative(path): expected for path, expected in normalized.items()}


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


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    preflight = verify_preflight_reference(output)
    audit_marker = verify_marker(output / "audit", "audit_complete.json")
    if audit_marker.get("status") != "complete_training_metadata_audit":
        raise ValueError("Source-independence metadata audit is not complete.")
    audit = read_json(output / "audit/source_independence_audit.json")
    if (audit.get("training_only") is not True or audit.get("scored_or_calibration_data_used") is not False
            or not audit.get("guards") or any(value is not True for value in audit["guards"].values())):
        raise ValueError("Source-independence audit lacks passing fitting-only metadata guards.")
    if (file_hash(project_path(audit["input"]["path"])) != audit["input"]["sha256"]
            or audit_marker["input_sha256"] != audit["input"]["sha256"]):
        raise ValueError("Source-independence audit input bytes changed.")
    for name, expected in audit["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError("Source-independence audit source changed before freezing.")
    audit_inputs = verify_training_audit_evidence(audit, audit_marker)
    origin_data = verify_marker(ORIGIN / "data", "data_complete.json")
    for name in DATA_FILES:
        verified_copy(ORIGIN / "data" / name, output / "data" / name, origin_data["outputs_sha256"][name])
    immutable_json(output / "data/data_complete.json", {"status": "complete",
        "origin_data_complete_sha256": file_hash(ORIGIN / "data/data_complete.json"),
        "outputs_sha256": {name: file_hash(output / "data" / name) for name in DATA_FILES},
        "preparation": "Exact verified partition copies. No image or label modifications and no resplitting.",
        "opened_protected_images": False})
    origin_plan = read_json(ORIGIN / "experiment_plan.json")
    for name in ("baseline_verification.json", "natural_canonical_scores.csv"):
        source = ORIGIN / "baseline" / name
        expected = origin_plan["input_sha256"][relative(source)]
        verified_copy(source, output / "baseline" / name, expected)
    frame = pd.read_csv(output / "data/base_training_manifest.csv", low_memory=False)
    if file_hash(output / "data/base_training_manifest.csv") != audit_marker["input_sha256"]:
        raise ValueError("Audit was computed from a different training manifest.")
    fitting = frame.loc[frame.study_role.eq("fit")].copy()
    metadata_hash = digest(canonical_frame(fitting)[list(METADATA_COLUMNS)].to_dict("records"))
    if metadata_hash != audit_marker["fitting_metadata_sha256"] or metadata_hash != audit["fitting_metadata_sha256"]:
        raise ValueError("Audited fitting metadata identity differs.")
    weights = {"control": derive_base_source_weights(fitting), "candidate": derive_class_independent_source_weights(fitting)}
    if weights["control"] == weights["candidate"]:
        raise ValueError("Source-independence intervention is empty.")
    for arm, values in weights.items():
        if read_json(output / "audit" / f"{arm}_source_weights.json") != values:
            raise ValueError("Audit source masses differ from independent fitting-only derivation.")
    median = pd.to_numeric(fitting.age_approx, errors="coerce").median()
    median = float(median) if np.isfinite(median) else 50.
    rounding = {}
    for seed in SEEDS:
        pair_policies = {}
        for arm in ("control", "candidate"):
            policy = make_policy(fitting, weights[arm], seed=seed, head_epochs=2, fine_tune_epochs=4,
                steps_per_epoch=1000, batch_size=4, metadata_age_median=median)
            immutable_json(output / "policies" / f"{arm}_{seed}.json", policy)
            pair_policies[arm] = policy
        rounding[str(seed)] = verify_realized_source_rounding(fitting, **pair_policies)
    runtime = runtime_versions()
    external = make_external_record(output, fitting, runtime)
    inputs = [PREFLIGHT, output / "preflight_reference.json", output / "audit/audit_complete.json",
        output / "audit/source_independence_audit.json", output / "audit/control_source_weights.json",
        output / "audit/candidate_source_weights.json", output / "data/data_complete.json",
        output / "baseline/baseline_verification.json", output / "baseline/natural_canonical_scores.csv",
        output / "seed_42/control/external_control.json", ROOT / ".keras/models/efficientnetv2-b1_notop.h5"]
    inputs += [output / "data" / name for name in DATA_FILES] + sorted((output / "policies").glob("*.json"))
    bindings = {relative(path): file_hash(path) for path in inputs}
    bindings.update(audit_inputs)
    bindings.update(external["files_sha256"])
    bindings.update(preflight["checked_sha256"])
    path = output / "experiment_plan.json"
    registered_at = read_json(path)["preregistered_at"] if path.exists() else now()
    plan = {"version": 1, "preregistered_at": registered_at,
        "hypothesis": "Removing the sampler-induced association between source and binary class may reduce source-specific false alarms while preserving melanoma sensitivity.",
        "single_changed_factor": "Set both class-conditional source weights to the original control marginal source mass m(s)=0.75*w0(s)+0.25*w1(s). Preserve expected marginal source exposure and conditional uniform patient, then lesion, then photo sampling. Melanoma exposure is 25% overall and 25% within each source in expectation; integer quota rounding is disclosed.",
        "audit": "Numerical source weights use fitting metadata only. Previously saved training-only grouped OOF predictions provide descriptive support, not causal proof. No current calibration/scored labels determine source weights; this next hypothesis was formulated after prior development outcomes had already been inspected.",
        "initialization": "Candidate and repeat controls start fresh ImageNet; pilot reuses the fixed completed fresh-ImageNet seed42 control. Exact initial variable/RNG hashes and metadata schemas must match per seed.",
        "source_weights": weights, "input_sha256": bindings,
        "allocation_tradeoff": {"interpretation": "A source/class-independence hypothesis, not a proven shortcut correction or a correction to clinical prevalence. Expected total source mass remains unchanged; class-specific patient and lesion contributions intentionally change.",
            "source_mass_comparison": audit["source_mass_comparison"],
            "realized_stage_source_rounding": rounding},
        "code_sha256": {name: file_hash(ROOT / name) for name in CODE}, "runtime": runtime,
        "pilot_seed": 42, "conditional_repeat_seeds": [137, 314], "maximum_new_training_runs": 5,
        "budget_per_run": {"head_epochs": 2, "fine_epochs": 4, "microbatches_per_epoch": 1000,
            "batch_size": 4, "accumulation": 4, "image_draws": 24000, "nominal_optimizer_updates": 1500},
        "compute_estimate": "Local GTX1650: pilot approximately30minutes new candidate training plus10minutes inference; cached control requires no new GPU work. Conditional repeat pairs approximately75minutes each. No paid services.",
        "process_timeout_seconds": 10800,
        "partitions": "Exact November4 partitions: original train80%fit/20%selection, original validation50%calibration/50%scoring. No new split, SIIM, hard-negative weights, or diagnosis reweighting.",
        "selection": "Best direct-head specificity at95% selection sensitivity across best head/fine checkpoints, with earliest stage/epoch ties. No calibration/scoring checkpoint selection.",
        "calibration": "Fixed97.5% empirical sensitivity from calibration labels only. Recompute cached control threshold and require exact match to its prior frozen policy. Freeze all new thresholds before fresh candidate scoring; old control scoring cache already exists and is explicitly reused.",
        "success": "Candidate must beat BOTH matched control and natural reference: >=20% fewerFP, >=95% sensitivity, no extra totalFN, higher accuracy/balancedaccuracy; each source sensitivity loss<=3pp AND extraFN<=1; specificity loss<=3pp.",
        "repeat_rule": "Run seeds137/314 only if all pilot gates pass against both references. Each repeated seed passes sensitivity/noextraFN/source/accuracy gates; meanFP reduction>=20%; every paired specificity95%CI lower>0.",
        "uncertainty": "Same2000 paired group-bootstrap replicates and seed20261104; separately resample calibration/scoring groups and refit thresholds. Conditional on fixed models and reused development data.",
        "stopping": "One fixed candidate and pilot. Stop on any failed primary gate; otherwise exactly two further matched pairs, then stop. No fallback candidate or seed/threshold/budget search.",
        "control_reuse": {"seed": 42, "reference_record": relative(output / "seed_42/control/external_control.json"),
            "reference_sha256": file_hash(output / "seed_42/control/external_control.json"),
            "new_training": False, "new_inference": False, "outcome_based_control_selection": False,
            "scored_cache_predates_current_threshold_freeze": True},
        "evaluation_implementation": "Unchanged prior statistical evaluator with candidate-to-legacy-siim column alias; no SIIM images are added.",
        "limitations": ["Reused development cohort and inspected prior control scores; this is not independent confirmation.",
            "The seed42 control is hash-verified historical computation, not contemporaneously retrained; both arms share the pinned recipe and runtime but run at different times.",
            "The intervention was motivated after reviewing prior development outcomes; fitting-only weight derivation does not erase that adaptive research history.",
            "Recorded lesions are not proven independent patients; DERM image IDs are lesion proxies.",
            "Both positive and negative source draws change. Expected marginal source mass, total class exposure, and within-source/class conditional probabilities remain fixed; largest-remainder stage rounding can change realized total source draws by one.",
            "The old mixed patient/lesion counting convention still determines expected total source allocation. This experiment targets only source/class association, not global underexposure or unknown biological identities.",
            "Training-only source-score differences may reflect diagnosis, image acquisition, or lesion difficulty. They do not establish a causal source shortcut or guarantee improvement.",
            "Natural reference used a longer budget and reused-validation selection; the matched control isolates this intervention.",
            "No clinical readiness, technological ceiling, or automatic model promotion follows from this pilot."],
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
    runs = {"control": project_path(record["run_dir"], ORIGIN) if record else legacy.train_arm(output, plan, seed, "control"),
            "candidate": legacy.train_arm(output, plan, seed, "candidate")}
    initial = [read_json(run / "model_initialization.json") for run in runs.values()]
    schemas = [read_json(run / "metadata_schema.json") for run in runs.values()]
    if initial[0] != initial[1] or schemas[0] != schemas[1]:
        raise ValueError("Matched initialization or unknown-metadata schema differs.")
    immutable_json(pair / "matched_initialization.json", {"identical": True, "initialization": initial[0],
        "metadata_schema_sha256": file_hash(runs["control"] / "metadata_schema.json"), "control_is_external": record is not None})
    fresh_arms = ("candidate",) if record else ("control", "candidate")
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
        "control_reuse": {"external": record is not None, "new_training": record is None, "new_inference": record is None,
            "scored_cache_predates_current_threshold_freeze": record is not None},
        "hypothesis": "Class-independent source mass with original expected source totals and within-source/class conditional sampling unchanged."})
    save_json(pair / "report.json", report)
    save_csv(calibration, pair / "calibration_scores.csv")
    save_csv(scoring, pair / "scoring_scores.csv")
    save_csv(decisions, pair / "scored_decisions.csv")
    names = ["report.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv",
        "frozen_operating_policy.json", "matched_initialization.json"]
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
            if (output / "study_complete.json").exists():
                check_frozen(plan)
                external_control(output, plan)
                verify_marker(output, "study_complete.json")
                print("Bounded source-independence study already complete.", flush=True)
                return
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]["pilot_success"]:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
                decision = summarize_repeats(reports)
            else:
                decision = {"accepted": False, "reason": "Pilot failed an original primary gate; conditional repeat seeds not run.",
                    "comparisons": reports[42]["comparisons"]}
            save_json(output / "study_result.json", {"decision": decision, "completed_seeds": list(reports),
                "unattempted_seeds": [seed for seed in SEEDS if seed not in reports], "external_control_seed": 42,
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
