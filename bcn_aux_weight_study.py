"""One fixed auxiliary-weight increase selected after a fitting-only audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from artifact_io import save_csv
from compare_model_runs import file_hash
from controlled_sampling import make_policy, derive_base_source_weights, load_policy
from development_evaluation import fit_recall_threshold
from foundation_common import ROOT, fingerprint, save_json
import positive_tail_study as shared
import controlled_error_study as previous
import run_siim_diversity_study as legacy
import bcn_border_study as border_reference
from siim_diversity_evaluation import summarize_repeats

OUTPUT = ROOT / "artifacts/bcn_aux_weight_20261106"
AUDIT_ROOT = ROOT / "artifacts/bcn_remaining_20261106"
ORIGIN = shared.ORIGIN
ARMS = shared.ARMS
SEEDS = (42, 137, 314)
DATA_FILES = shared.DATA_FILES
CODE = tuple(dict.fromkeys((*border_reference.CODE,
    "bcn_aux_weight_study.py", "test_bcn_aux_weight_study.py", "launch_bcn_aux_weight_study.sh",
    "check_bcn_aux_weight_software.py",
    "verify_bcn_aux_weight_study.py", "test_verify_bcn_aux_weight_study.py",
    "write_bcn_aux_weight_report.py", "test_write_bcn_aux_weight_report.py",
    "bcn_remaining_aux_audit.py", "test_bcn_remaining_aux_audit.py", "complete_bcn_aux_audit.py",
    "artifacts/bcn_remaining_20261106/audit/audit_remaining.py")))
read_json, now = legacy.read_json, legacy.now
immutable_json, verify_marker = legacy.immutable_json, legacy.verify_marker
check_frozen, child_run = legacy.check_frozen, legacy.child_run
relative, project_path = shared.relative, shared.project_path
def training_arguments(output, arm, seed):
    arguments = previous.training_arguments(output, arm, seed)
    if arm == "candidate":
        arguments[arguments.index("--diagnosis-loss-weight") + 1] = "0.5"
    return arguments


def same_sampling(fitting, control_path, candidate_path):
    if file_hash(control_path) != file_hash(candidate_path):
        raise ValueError("The auxiliary-loss experiment must preserve the complete sampling policy.")
    control, left = load_policy(control_path, fitting)
    candidate, right = load_policy(candidate_path, fitting)
    if control != candidate or any(not np.array_equal(left[k], right[k]) for k in left):
        raise ValueError("Matched sampling draws differ.")
    return {"policy_sha256": file_hash(control_path), "all_draws_identical": True,
        "stage_draws": {key: len(value) for key, value in left.items()}}


def add_bcn_gate(report):
    original = bool(report["pilot_success"])
    values = report["scoring"]
    left = values["control"]["by_source"]["BCN20000"]["specificity"]
    right = values["candidate"]["by_source"]["BCN20000"]["specificity"]
    passed = bool(left is not None and right is not None and np.isfinite([left, right]).all() and right > left)
    report.update(original_primary_gates_passed=original,
        bcn_specificity_strictly_higher_vs_control=passed, pilot_success=original and passed)
    return report


def repeated_decision(reports):
    result = summarize_repeats(reports)
    original = bool(result["robust_development_success"])
    bcn = all(report["bcn_specificity_strictly_higher_vs_control"] is True for report in reports.values())
    result.update(original_robust_development_success=original,
        every_seed_bcn_specificity_strictly_higher=bcn,
        robust_development_success=original and bcn, accepted=original and bcn)
    return result


def software_evidence(output):
    path = output / "software_verification.json"
    evidence = read_json(path)
    checks = evidence.get("checks", [])
    if not checks or any(x.get("passed") is not True or not isinstance(x.get("tests"), int) or x["tests"] < 1 for x in checks):
        raise ValueError("Passed software checks are required before study freeze.")
    required = {"bcn_aux_weight_study.py", "train_multitask.py", "bcn_remaining_aux_audit.py",
        "evaluate_siim_diversity_gpu.py", "verify_bcn_aux_weight_study.py", "check_bcn_aux_weight_software.py"}
    if not required <= set(evidence.get("pretraining_source_sha256", {})):
        raise ValueError("Software evidence omits critical study sources.")
    for key in ("pretraining_source_sha256", "reporting_source_sha256"):
        if not evidence.get(key):
            raise ValueError("Software source bindings missing.")
        for name, expected in evidence[key].items():
            if file_hash(project_path(name)) != expected:
                raise ValueError("Source changed after successful software checks: " + name)
    bindings = {relative(path): file_hash(path)}
    def checked(name, expected):
        item = (output / name).resolve()
        if not item.is_relative_to(output.resolve()) or file_hash(item) != expected:
            raise ValueError("Software evidence changed or escaped the study.")
        bindings[relative(item)] = expected
        return item
    logs = evidence.get("logs_sha256", {})
    if not logs or any(row["log"] not in logs for row in checks):
        raise ValueError("Software check log is unbound.")
    for name, sha in logs.items():
        checked(name, sha)
    attempts = evidence.get("attempt_records_sha256", {})
    success = f"software_attempts/attempt_{evidence.get('attempt')}.json"
    if success not in attempts:
        raise ValueError("Software successful attempt missing.")
    for name, sha in attempts.items():
        attempt = read_json(checked(name, sha))
        if name == success and attempt != {k: v for k, v in evidence.items() if k != "attempt_records_sha256"}:
            raise ValueError("Software successful attempt differs from finalized evidence.")
        for log, digest in attempt.get("logs_sha256", {}).items():
            checked(log, digest)
    return bindings


def audit_evidence(output):
    gradient_dir = AUDIT_ROOT / "gradient_audit"
    marker = verify_marker(gradient_dir, "audit_complete.json")
    if marker.get("scored_or_calibration_data_used") is not False:
        raise ValueError("Gradient audit lacks its explicit fitting-only boundary.")
    gradient = read_json(gradient_dir / "gradient_results.json")
    if (gradient.get("status") != "complete" or gradient.get("training_only") is not True
            or gradient.get("optimizer_steps") != 0
            or gradient.get("auxiliary_ablation_relevance_gate_passed") is not False):
        raise ValueError("Preserve the completed fitting diagnostic and its failed auxiliary-removal gate.")
    groups = {(row["fold"], row["stratum"]): row for row in gradient["groups"] if row["diagnosis"] == "ALL"}
    for fold in (0, 1):
        for stratum in ("FP", "MEL"):
            row = groups[(fold, stratum)]
            if row["feature"]["mean_q"] <= 0 or row["projection_parameters"]["mean_q"] <= 0:
                raise ValueError("Post-audit positive-gradient rationale does not match the recorded evidence.")
    remaining_path = AUDIT_ROOT / "audit/remaining_oof_audit.json"
    remaining = read_json(remaining_path)
    bindings = {}

    def bind(path, expected=None):
        digest = file_hash(path)
        if expected is not None and digest != expected:
            raise ValueError("Fitting audit binding changed: " + str(path))
        bindings[relative(path)] = digest
        return digest

    for name, sha in remaining["inputs_sha256"].items():
        bind(ORIGIN / "audit" / name, sha)
    bind(ORIGIN / "audit/audit_complete.json", remaining["audit_complete_sha256"])
    bind(AUDIT_ROOT / "audit/audit_remaining.py", remaining["code_sha256"])
    for name, sha in marker.get("inputs_sha256", {}).items():
        bind(project_path(name), sha)
    for name, sha in marker["outputs_sha256"].items():
        bind(gradient_dir / name, sha)
    paths = {"remaining_audit": remaining_path, "gradient_audit": gradient_dir / "gradient_results.json",
        "gradient_plan": gradient_dir / "audit_plan.json", "gradient_marker": gradient_dir / "audit_complete.json",
        "rejected_proposal_record": ROOT / "artifacts/bcn_binary_20261106/proposal_decision.json"}
    rejected = read_json(paths["rejected_proposal_record"])
    if (rejected.get("decision") != "rejected_before_training" or rejected.get("training_runs") != 0
            or rejected.get("original_gradient_gate_passed") is not False
            or rejected.get("gradient_results_sha256") != file_hash(paths["gradient_audit"])):
        raise ValueError("Original untrained auxiliary-removal rejection is not preserved.")
    if list((ROOT / "artifacts/bcn_binary_20261106").glob("seed_*/candidate/training/run_*")):
        raise ValueError("The rejected removal proposal must never have been trained.")
    audit = {"completed_at_utc": marker["completed_at_utc"], "training_only": True,
        "scored_or_calibration_data_used": False, "auxiliary_treatment": "double_auxiliary_loss_v1",
        "original_auxiliary_removal_gate_passed": False,
        "intervention_selected_after_fitting_audit": True,
        "candidate_justification": "post_audit_local_alignment",
        "rejected_proposal": "Zero auxiliary loss considered, diagnostic gate failed, never trained. Its original negative result remains unchanged.",
        "counterevidence": "Fold0 true-negative projection mean q=-0.4918; stronger auxiliary supervision may create false positives. Fold1 true-negative effect is small and positive. No HAM/DERM gradient diagnostic was run.",
        "limitations": "Inference-mode local shared-feature/projection gradient compatibility; not a global optimizer trajectory or causal proof."}
    for key, path in paths.items():
        audit[key + "_path"] = relative(path)
        audit[key + "_sha256"] = bind(path)
    audit["inputs_sha256"] = dict(bindings)
    directory = output / "audit"
    immutable_json(directory / "audit.json", audit)
    immutable_json(directory / "audit_complete.json", {"status": "complete",
        "completed_at_utc": audit["completed_at_utc"], "inputs_sha256": audit["inputs_sha256"],
        "outputs_sha256": {"audit.json": file_hash(directory / "audit.json")}})
    bind(directory / "audit.json"); bind(directory / "audit_complete.json")
    return audit, bindings


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    software = software_evidence(output)
    preflight = shared.verify_preflight_reference(output)
    audit, audited_inputs = audit_evidence(output)
    independent_path = output / "audit_independent_verification.json"
    independent = read_json(independent_path)
    if independent.get("status") != "passed" or independent.get("issues") != [] or not independent.get("checked_sha256"):
        raise ValueError("Independent fitting audit verification must pass before training.")
    audited_inputs[relative(independent_path)] = file_hash(independent_path)
    for name, sha in independent["checked_sha256"].items():
        path = project_path(name)
        if file_hash(path) != sha:
            raise ValueError("Independently checked audit artifact changed.")
        audited_inputs[relative(path)] = sha
    data = verify_marker(ORIGIN / "data", "data_complete.json")
    for name in DATA_FILES:
        previous.verified_copy(ORIGIN / "data" / name, output / "data" / name, data["outputs_sha256"][name])
    immutable_json(output / "data/data_complete.json", {"status": "complete",
        "origin_data_complete_sha256": file_hash(ORIGIN / "data/data_complete.json"),
        "outputs_sha256": {name: file_hash(output / "data" / name) for name in DATA_FILES},
        "preparation": "Original metadata, identities, labels and image preprocessing unchanged; candidate changes only auxiliary loss weight.",
        "opened_protected_images": False})
    original_plan = read_json(ORIGIN / "experiment_plan.json")
    for name in ("baseline_verification.json", "natural_canonical_scores.csv"):
        source = ORIGIN / "baseline" / name
        previous.verified_copy(source, output / "baseline" / name, original_plan["input_sha256"][relative(source)])
    frame = pd.read_csv(output / "data/base_training_manifest.csv", low_memory=False)
    fitting = frame.loc[frame.study_role.eq("fit")].copy()
    if not fitting.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Unexpected fitting identities.")
    weights = derive_base_source_weights(fitting)
    median = float(pd.to_numeric(fitting.age_approx, errors="coerce").median())
    proofs = {}
    for seed in SEEDS:
        policy = make_policy(fitting, weights, seed=seed, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=1000, batch_size=4, metadata_age_median=median)
        for arm in ("control", "candidate"):
            immutable_json(output / "policies" / f"{arm}_{seed}.json", policy)
        proofs[str(seed)] = same_sampling(fitting, output / "policies" / f"control_{seed}.json", output / "policies" / f"candidate_{seed}.json")
    runtime = shared.runtime_versions()
    external = shared.make_external_record(output, fitting, runtime)
    historical = {}
    inputs = [output / "data/data_complete.json", output / "preflight_reference.json",
        output / "baseline/baseline_verification.json", output / "baseline/natural_canonical_scores.csv",
        output / "seed_42/control/external_control.json", ROOT / ".keras/models/efficientnetv2-b1_notop.h5"]
    inputs += [output / "data" / name for name in DATA_FILES] + sorted((output / "policies").glob("*.json"))
    for name in ("siim_diversity_20261104", "training_error_study_20261104", "source_allocation_20261106",
            "source_independence_20261106", "budget_extension_20261106", "positive_tail_20261106", "bcn_border_20261106"):
        directory = ROOT / "artifacts" / name
        verify_marker(directory, "study_complete.json")
        result = read_json(directory / "study_result.json")
        if result["decision"].get("accepted") is not False:
            raise ValueError("Prior failure/exclusion premise changed.")
        historical[name] = {"accepted": False, "reason": result["decision"]["reason"],
            "study_complete_sha256": file_hash(directory / "study_complete.json"),
            "study_result_sha256": file_hash(directory / "study_result.json")}
        inputs += [directory / "study_complete.json", directory / "study_result.json"]
    bindings = {relative(path): file_hash(path) for path in inputs}
    bindings.update(software); bindings.update(audited_inputs)
    bindings.update(external["files_sha256"]); bindings.update(preflight["checked_sha256"])
    path = output / "experiment_plan.json"
    plan = {"version": 1, "preregistered_at": read_json(path)["preregistered_at"] if path.exists() else now(),
        "hypothesis": "Auxiliary gradients locally support the binary objective on BCN false positives and melanoma in both fitting OOF folds. Increasing the auxiliary weight from0.25to0.5 may improve shared discrimination. The fixed increase tests a post-audit hypothesis, not a proven cause or an optimized weight.",
        "single_changed_factor": "Auxiliary categorical-crossentropy weight 0.25 to 0.5. Full model topology, random calls, initialization, BCE, regularizers, optimizer, sampling, augmentation and inference remain unchanged.",
        "auxiliary_treatment": "double_auxiliary_loss_v1",
        "diagnosis_loss_weights": {"control": .25, "candidate": .5},
        "selection_timing": "The fixed0.5 candidate was selected AFTER inspecting only the fitting-only gradient diagnostic; registered here BEFORE any training or new outer evaluation. It was not prespecified by the earlier diagnostic.",
        "rejected_untrained_proposal": {"auxiliary_loss_weight": 0., "original_diagnostic_gate_passed": False,
            "trained": False, "reason": "Auxiliary-removal premise was contradicted by replicated positive FP/MEL gradient alignment; its failed diagnostic gate is not redefined."},
        "counterevidence": "Fold0 true-negative projection q averages-0.4918 and existing local reversals occur in6/47; a fixed2x linear proxy gives16/47. Fold1true negatives align weakly. This is a real specificity-regression risk; no strength grid or fallback is permitted.",
        "audit": "Original fitting-only grouped OOF records and deterministic image sample through the corresponding held-out OOF model. Shared-feature inference-mode gradient compatibility is a local diagnostic, not optimizer trajectory or causal proof. Prior development outcomes were already known.",
        "prior_completed_experiments": historical,
        "prior_exclusions": "No repeat of failed data addition, sampler weighting/reallocation/independence, extended training, positive-tail emphasis, border trimming, frozen classifiers, feature fusion or ensemble search. New fitting-only gradient measurement motivates one fixed auxiliary-weight increase; the removal proposal failed before any training.",
        "inner_gate": "Candidate must strictly improve matched-control inner specificity at95% before any new calibration/scored inference; otherwise stop that pair without outer scores.",
        "initialization": "Fresh ImageNet only; matched model/RNG fingerprints; fixed completed seed42 control reused transparently. No project checkpoint warm start.",
        "source_weights": {"control": weights, "candidate": weights}, "schedule_proofs": proofs,
        "input_sha256": bindings, "code_sha256": {name: file_hash(ROOT / name) for name in CODE}, "runtime": runtime,
        "pilot_seed": 42, "conditional_repeat_seeds": [137, 314], "maximum_new_training_runs": 5,
        "budget_per_run": {"head_epochs": 2, "fine_epochs": 4, "microbatches_per_epoch": 1000,
            "batch_size": 4, "accumulation": 4, "image_draws": 24000, "nominal_optimizer_updates": 1500},
        "training_implementation": "Original train_multitask.py for both arms, using its existing diagnosis-loss-weight argument. No adapter, loss implementation, optimizer, architecture, callback or preprocessing rewrite.",
        "compute_estimate": "Local GTX1650 pilot approximately35–60minutes including inference if inner gate passes. Conditional matched repeat pairs approximately90–120minutes each; five new training runs maximum, no paid services.",
        "process_timeout_seconds": 10800,
        "partitions": "Exact original train80%fit/20%selection and validation50%calibration/50%scoring grouped identities; no split search or protected test/HIBA/external inference.",
        "selection": "Best direct-head inner specificity@95% across completed head/fine epochs; earliest stage/epoch ties. Strict aggregate inner improvement gate.",
        "calibration": "Fixed97.5% empirical melanoma sensitivity from calibration labels only, global threshold frozen before fresh scoring. No source-specific thresholds or score blending.",
        "success": "All original gates versus BOTH matched control and natural: >=20% fewerFP, >=95% sensitivity, no extra totalFN, higher accuracy/BA; each-source sensitivity loss<=3pp and extraFN<=1, specificity loss<=3pp. Additionally BCN specificity must strictly increase versus matched control.",
        "repeat_rule": "Only a fully passing pilot authorizes exactly137/314 matched pairs; complete both training pairs. Any inner failure rejects overall study without scoring that pair. Original robust repeat rules plus BCN-specificity gain for every seed.",
        "uncertainty": "Original2000 paired group-bootstrap replicates, seed20261104, separate calibration/scoring resampling with thresholds refit; conditional on fitted models and reused development data.",
        "stopping": "One fixed0.5 auxiliary-weight candidate selected from fitting-only audit evidence. Stop after any pilot gate failure, otherwise finish exactly two matched repeat pairs and stop. No weight search, fallback intervention, threshold adjustment or extra seed.",
        "control_reuse": {"seed": 42, "reference_record": relative(output / "seed_42/control/external_control.json"),
            "reference_sha256": file_hash(output / "seed_42/control/external_control.json"), "new_training": False,
            "new_inference": False, "outcome_based_control_selection": False, "scored_cache_predates_current_threshold_freeze": True},
        "limitations": ["Shared-feature task-gradient conflict in inference mode does not prove net interference under dropout, augmentation, batch accumulation and AdamW.",
            "The diagnostic is deliberately stratified and enriched for errors; its aggregate is not population prevalence or clinical risk.",
            "Increasing auxiliary supervision may impair already-correct negatives despite local alignment on sampled false positives. Rare-class argmax collapse does not establish that insufficient auxiliary weight caused the errors.",
            "Missing patient identities and recorded lesion proxies limit independence. Reused development cohorts and adaptive history are not independent confirmation.",
            "Natural reference has a different longer budget and historical validation selection; cached pilot control is noncontemporaneous.",
            "No release replacement, publication or automatic promotion."],
        "test_inference": False, "independent_confirmation_eligible": False, "automatic_promotion": False,
        "arguments": {str(seed): {arm: training_arguments(output, arm, seed) for arm in ("control", "candidate")} for seed in SEEDS}}
    immutable_json(path, plan)
    # Round-trip uses the same producer serialization, not compact policy hashes.
    if fingerprint(read_json(path)) != fingerprint(plan):
        raise ValueError("Saved plan fingerprint did not round-trip.")
    for name in CODE:
        previous.verified_copy(ROOT / name, output / "code_snapshot" / name, plan["code_sha256"][name])
    return plan


def train_arm(output, plan, seed, arm):
    directory = output / f"seed_{seed}" / arm
    marker = directory / "training_complete.json"
    if marker.exists():
        return project_path(verify_marker(directory, marker.name)["run_dir"])
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) > 1:
        raise ValueError("Ambiguous resumable run.")
    script = "train_multitask.py"
    command = [sys.executable, str(ROOT / script), *plan["arguments"][str(seed)][arm]]
    if runs:
        command += ["--resume-run-dir", str(runs[0])]
    duration = child_run(output, f"seed{seed}_{arm}_training", command, directory / "training.log", plan)
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one completed training run.")
    run = runs[0]
    immutable_json(directory / "selection.json", shared.select_checkpoint(run, 4))
    artifacts = [p for p in run.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".keras", ".h5"}]
    artifacts += [directory / "selection.json", directory / "training.attempts.json"]
    save_json(marker, {"completed_at": now(), "run_dir": str(run), "last_attempt_runtime_seconds": duration,
        "outputs_sha256": {str(p.relative_to(directory)): file_hash(p) for p in artifacts}})
    return run


def verify_inference(destination, run, manifest, selected, arm, plan):
    result = legacy.verify_inference(destination, run, manifest, selected)
    recipe = read_json(destination / "inference_plan.json")
    config = read_json(run / "run_config.json")
    if config.get("diagnosis_loss_weight") != plan["diagnosis_loss_weights"][arm]:
        raise ValueError("Inference checkpoint has the wrong supervised auxiliary loss.")
    if recipe.get("run_config_sha256") != file_hash(run / "run_config.json"):
        raise ValueError("Inference does not bind its exact training configuration.")
    if any(key in config for key in ("auxiliary_treatment", "auxiliary_training_wrapper_sha256", "border_treatment")):
        raise ValueError("Both arms must use the original trainer without an adapter.")
    return result


def run_pair(output, plan, seed):
    check_frozen(plan)
    pair = output / f"seed_{seed}"
    record = shared.external_control(output, plan) if seed == 42 else None
    if (pair / "pair_complete.json").exists():
        verify_marker(pair, "pair_complete.json")
        report = read_json(pair / "report.json")
        if report.get("seed") != seed or report.get("plan_fingerprint") != fingerprint(plan):
            raise ValueError("Completed pair belongs to a different seed or frozen plan.")
        return report
    runs = {"control": project_path(record["run_dir"], ORIGIN) if record else train_arm(output, plan, seed, "control"),
        "candidate": train_arm(output, plan, seed, "candidate")}
    initial = [read_json(run / "model_initialization.json") for run in runs.values()]
    schemas = [read_json(run / "metadata_schema.json") for run in runs.values()]
    if initial[0] != initial[1] or schemas[0] != schemas[1]:
        raise ValueError("Matched initialization or unknown metadata differs.")
    immutable_json(pair / "matched_initialization.json", {"identical": True, "initialization": initial[0],
        "metadata_schema_sha256": file_hash(runs["control"] / "metadata_schema.json"), "control_is_external": record is not None})
    gate = shared.inner_selection_gate(pair, record)
    fresh_arms = ("candidate",) if record else ("control", "candidate")
    if not gate["passed"]:
        if any((pair / arm / role).exists() for arm in fresh_arms for role in ("calibration", "scoring")):
            raise ValueError("Inner-rejected pair has outer inference artifacts.")
        report = {"seed": seed, "plan_fingerprint": fingerprint(plan), "pilot_success": False,
            "inner_selection_gate_passed": False, "outer_evaluation_skipped": True,
            "original_primary_gates_passed": False, "bcn_specificity_strictly_higher_vs_control": None,
            "reason": "Candidate did not strictly improve matched-control inner specificity at95% sensitivity.",
            "selection_gate": gate, "comparisons": {}, "control_reuse": {"external": record is not None,
                "new_training": record is None, "new_inference": False, "scored_cache_predates_current_threshold_freeze": record is not None}}
        save_json(pair / "report.json", report)
        names = ["report.json", "inner_selection_gate.json", "matched_initialization.json"]
        names += [f"{arm}/{name}" for arm in fresh_arms for name in ("selection.json", "training_complete.json")]
    else:
        for role in ("calibration", "scoring"):
            for arm in fresh_arms:
                run = runs[arm]; destination = pair / arm / role
                selected = read_json(pair / arm / "selection.json")["selected"]
                manifest = output / "data" / ("calibration_manifest.csv" if role == "calibration" else "scored_manifest.csv")
                if role == "scoring":
                    previous.bind_scoring_policy(pair, arm)
                if not (destination / "inference_complete.json").exists():
                    script = "evaluate_siim_diversity_gpu.py"
                    command = [sys.executable, str(ROOT / script), "--model", selected["checkpoint"],
                        "--expected-model-sha256", selected["sha256"], "--run-dir", str(run), "--manifest", str(manifest),
                        "--output", str(destination), "--seed", str(seed)]
                    child_run(output, f"seed{seed}_{arm}_{role}", command, pair / arm / f"{role}.log", plan)
                verify_inference(destination, run, manifest, selected, arm, plan)
            if role == "calibration":
                calibration = shared.combine_scores(output, seed, role, record)
                thresholds = {arm: fit_recall_threshold(calibration.target, calibration[arm], .975) for arm in ARMS}
                shared.freeze_policy(pair, output / "data/calibration_manifest.csv", thresholds, record)
        if record:
            shared.verify_external_record(record)
        scoring = shared.combine_scores(output, seed, "scoring", record)
        report, decisions = previous.evaluate_candidate(calibration, scoring)
        if report["thresholds"] != read_json(pair / "frozen_operating_policy.json")["thresholds"]:
            raise ValueError("Scoring changed the frozen threshold.")
        add_bcn_gate(report)
        report.update(seed=seed, plan_fingerprint=fingerprint(plan), inner_selection_gate_passed=True,
            outer_evaluation_skipped=False, selection_gate=gate,
            control_reuse={"external": record is not None, "new_training": record is None,
                "new_inference": record is None, "scored_cache_predates_current_threshold_freeze": record is not None},
            hypothesis=plan["hypothesis"])
        save_json(pair / "report.json", report)
        save_csv(calibration, pair / "calibration_scores.csv"); save_csv(scoring, pair / "scoring_scores.csv")
        save_csv(decisions, pair / "scored_decisions.csv")
        names = ["report.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv",
            "frozen_operating_policy.json", "matched_initialization.json", "inner_selection_gate.json"]
        names += [f"{arm}/{name}" for arm in fresh_arms for name in ("selection.json", "training_complete.json",
            "calibration/inference_complete.json", "scoring/inference_complete.json", "calibration.attempts.json",
            "scoring.attempts.json", "scoring_policy_binding.json")]
    if record:
        names.append("control/external_control.json")
    save_json(pair / "pair_complete.json", {"completed_at": now(), "seed": seed,
        "inner_selection_gate_passed": gate["passed"], "outer_evaluation_skipped": not gate["passed"],
        "outputs_sha256": {name: file_hash(pair / name) for name in names},
        "external_input_hashes_bound_by_plan": record is not None})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(); output = args.output.resolve()
    if args.audit_only:
        audit_evidence(output); return
    if args.prepare_only:
        prepare(output); return
    import fcntl
    from run_foundation_experiment import assert_idle
    with (ROOT / "artifacts/recovery_pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_idle(); started = time.monotonic()
        try:
            plan = prepare(output); check_frozen(plan)
            if (output / "study_complete.json").exists():
                verify_marker(output, "study_complete.json")
                print("Bounded BCN auxiliary-loss study already complete.", flush=True); return
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]["pilot_success"]:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
                if any(report["outer_evaluation_skipped"] for report in reports.values()):
                    decision = {"accepted": False, "robust_development_success": False,
                        "reason": "A repeat failed inner selection; both repeat training pairs completed and rejected pairs received no outer inference."}
                else:
                    decision = repeated_decision(reports)
            else:
                reason = "Pilot failed inner selection; no new outer inference or repeat training."
                if not reports[42]["outer_evaluation_skipped"]:
                    reason = "Pilot failed an original scored primary gate or the additional BCN-specificity gate; conditional repeats not run."
                decision = {"accepted": False, "reason": reason, "comparisons": reports[42]["comparisons"]}
            save_json(output / "study_result.json", {"decision": decision, "completed_seeds": list(reports),
                "unattempted_seeds": [seed for seed in SEEDS if seed not in reports], "external_control_seed": 42,
                "unscored_seeds": [seed for seed, report in reports.items() if report["outer_evaluation_skipped"]],
                "independent_confirmation": False, "automatic_promotion": False,
                "last_driver_runtime_seconds": time.monotonic() - started})
            names = ["experiment_plan.json", "study_result.json", "preflight_reference.json", "data/data_complete.json",
                "audit/audit.json", "audit/audit_complete.json", "audit_independent_verification.json", "seed_42/control/external_control.json"]
            names += [f"seed_{seed}/pair_complete.json" for seed in reports] + [f"code_snapshot/{name}" for name in CODE]
            save_json(output / "study_complete.json", {"status": "complete", "completed_at": now(),
                "outputs_sha256": {name: file_hash(output / name) for name in names},
                "external_inputs": "Historical control remains at original paths; SHA-bound by plan."})
            save_json(output / "status.json", {"status": "complete", "updated_at": now(), "completed_seeds": list(reports)})
            print(json.dumps(read_json(output / "study_result.json"), indent=2), flush=True)
        except BaseException as error:
            save_json(output / "status.json", {"status": "failed", "updated_at": now(), "error": str(error)})
            raise


if __name__ == "__main__":
    main()
