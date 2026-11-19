"""Fixed fitting-only OOF audit for bounded positive patient-group exposure."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

import controlled_sampling as original
import positive_tail_sampling as sampling
import source_allocation_audit as prior
import source_independence_audit as previous
from write_source_allocation_report import local_path

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = prior.DEFAULT_MANIFEST
DEFAULT_OOF = ROOT / "artifacts/training_error_study_20261104/audit"
DEFAULT_VERIFICATION = DEFAULT_OOF.parent / "final_verification.json"
DEFAULT_OUTPUT = ROOT / "artifacts/positive_tail_20261106/audit"
EPSILON = 1e-7
SELECTED_FRACTION = .20
KEYS = previous.OOF_KEYS


def validate_oof(base_fit, oof):
    canonical = prior.fitting_frame(base_fit)
    sampling.canonical_fitting_frame(base_fit)
    expected = canonical[KEYS].drop_duplicates().sort_values(["source", "lesion_id"]).reset_index(drop=True)
    required = set(KEYS + ["study_role", "oof_fold", "direct_probability", "audit_threshold", "prediction"])
    if not required <= set(oof):
        raise ValueError("OOF predictions lack required fitting identities or scores.")
    result = oof.sort_values(["source", "lesion_id"]).reset_index(drop=True).copy()
    if result.duplicated(["source", "lesion_id"]).any():
        raise ValueError("Duplicate OOF recorded lesion.")
    if not result.study_role.eq("audit_oof").all() or set(result.oof_fold) != {0, 1}:
        raise ValueError("Only original two fitting-only OOF folds are permitted.")
    try:
        pd.testing.assert_frame_equal(result[KEYS], expected, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("OOF labels and identities differ from exact original fitting pool.") from error
    if result.groupby(["source", "split_group_id"]).oof_fold.nunique().ne(1).any():
        raise ValueError("A fitting group crosses OOF folds.")
    for column in ["direct_probability", "audit_threshold"]:
        values = pd.to_numeric(result[column], errors="raise")
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError("OOF scores and stored thresholds must be finite probabilities.")
    if result.groupby("oof_fold").audit_threshold.nunique().ne(1).any():
        raise ValueError("Saved OOF threshold is not constant within each fold.")
    predicted = (result.direct_probability >= result.audit_threshold).astype(int)
    if not result.prediction.eq(predicted).all():
        raise ValueError("OOF predictions disagree with the unchanged historical thresholds.")
    result["false_negative"] = result.target.eq(1) & predicted.eq(0)
    result["false_positive"] = result.target.eq(0) & predicted.eq(1)
    return canonical, result


def derive_positive_group_weights(base_fit, oof):
    _, predictions = validate_oof(base_fit, oof)
    positives = predictions.loc[predictions.target.eq(1)].copy()
    positives["positive_bce"] = -np.log(np.clip(positives.direct_probability.to_numpy(), EPSILON, 1-EPSILON))
    groups = positives.groupby(["source", "oof_fold", "split_group_id"], sort=True).agg(
        positive_lesion_count=("lesion_id", "nunique"), mean_positive_bce=("positive_bce", "mean")).reset_index()
    groups["selected"] = False
    for _, cell in groups.groupby(["source", "oof_fold"], sort=True):
        chosen = cell.sort_values(["mean_positive_bce", "split_group_id"], ascending=[False, True], kind="stable")
        groups.loc[chosen.head(int(np.floor(SELECTED_FRACTION*len(cell)))).index, "selected"] = True
    groups["group_weight"] = np.where(groups.selected, 2, 1).astype(int)
    groups["weight"] = groups.group_weight
    return groups[["source", "split_group_id", "oof_fold", "positive_lesion_count", "mean_positive_bce",
                   "group_weight", "selected", "weight"]].sort_values(["source", "oof_fold", "split_group_id"]).reset_index(drop=True)


def _two_head_agreement(predictions):
    columns = ["diagnosis_probability_"+name for name in sorted(original.DIAGNOSES)]
    if not set(columns) <= set(predictions):
        raise ValueError("Historical auxiliary probabilities are required for descriptive head agreement.")
    probabilities = predictions[columns].to_numpy(dtype=float)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1., atol=2e-6, rtol=0)):
        raise ValueError("Invalid historical auxiliary probability vector.")
    argmax = predictions[columns].idxmax(axis=1).str.replace("diagnosis_probability_", "", regex=False)
    rows = []
    for (source, fold), group in predictions.groupby(["source", "oof_fold"], sort=True):
        a, b = group.direct_probability.rank(), group.diagnosis_probability_MEL.rank()
        corr = a.corr(b)
        rows.append({"source": source, "oof_fold": int(fold), "spearman_direct_auxiliary_mel": None if pd.isna(corr) else float(corr)})
    return {"false_negative_melanoma_auxiliary_argmax": {str(k): int(v) for k, v in argmax.loc[predictions.false_negative].value_counts().sort_index().items()},
        "rank_correlations_by_source_fold": rows,
        "interpretation": "Agreement describes shared errors in existing fitting OOF models; it does not establish auxiliary-gradient interference or justify a score blend."}


def derive_audit(base_fit, oof):
    canonical, predictions = validate_oof(base_fit, oof)
    groups = derive_positive_group_weights(base_fit, oof)
    source_weights = original.derive_base_source_weights(canonical)
    control_p = original.expected_probabilities(canonical, source_weights)
    candidate_p = sampling.expected_probabilities(canonical, source_weights, groups)
    expected = canonical.assign(control_probability=control_p, candidate_probability=candidate_p)
    expected["candidate_to_control_ratio"] = candidate_p/control_p
    ages = pd.to_numeric(base_fit.age_approx, errors="coerce").dropna()
    if ages.empty or not ages.between(0, 100).all():
        raise ValueError("Fitting metadata lacks a valid shared age median.")
    median = float(ages.median())
    policies = {"control": original.make_policy(canonical, source_weights, metadata_age_median=median),
        "candidate": sampling.make_policy(canonical, source_weights, metadata_age_median=median, positive_group_weights=groups)}
    planned = {arm: original.exposure_report(canonical, policy) for arm, policy in policies.items()}
    stages, preservation = {}, {}
    targets, sources = canonical.target.to_numpy(), canonical.source.to_numpy()
    for stage in ("head", "finetune"):
        before, after = (np.asarray(policies[arm]["stages"][stage]["draw_indices"], dtype=int) for arm in ("control", "candidate"))
        negative = targets[before] == 0
        preservation[stage] = {"source_positions_identical": bool(np.array_equal(sources[before], sources[after])),
            "class_positions_identical": bool(np.array_equal(targets[before], targets[after])),
            "negative_positions_and_indices_identical": bool(np.array_equal(before[negative], after[negative])),
            "negative_draws": int(negative.sum()), "positive_draws": int((~negative).sum()),
            "control_negative_indices_sha256": original.digest(before[negative].tolist()),
            "candidate_negative_indices_sha256": original.digest(after[negative].tolist())}
        stages[stage] = {arm: canonical.iloc[policies[arm]["stages"][stage]["draw_indices"]]
            .groupby(["source", "target"]).size().rename("draws").reset_index().to_dict("records") for arm in policies}
    positive = predictions.loc[predictions.target.eq(1)].merge(groups[["source", "split_group_id", "selected"]],
        on=["source", "split_group_id"], validate="many_to_one")
    coverage = []
    for (source, fold), group in positive.groupby(["source", "oof_fold"], sort=True):
        selected = group.loc[group.selected]
        coverage.append({"source": source, "oof_fold": int(fold), "positive_groups": int(group.split_group_id.nunique()),
            "selected_groups": int(selected.split_group_id.nunique()), "positive_recorded_ids": len(group),
            "selected_positive_recorded_ids": len(selected), "false_negative_ids": int(group.false_negative.sum()),
            "selected_false_negative_ids": int(selected.false_negative.sum()),
            "groups_with_missed_melanoma": int(group.loc[group.false_negative].split_group_id.nunique()),
            "selected_groups_with_missed_melanoma": int(selected.loc[selected.false_negative].split_group_id.nunique())})
    group_errors = positive.groupby(["source", "oof_fold", "split_group_id"], sort=True).agg(
        positive_recorded_ids=("lesion_id", "size"), false_negative_ids=("false_negative", "sum"), selected=("selected", "first")).reset_index()
    group_mass = expected.loc[expected.target.eq(1)].groupby(["source", "split_group_id"]).agg(
        control_probability=("control_probability", "sum"), candidate_probability=("candidate_probability", "sum")).reset_index()
    group_mass["expected_multiplier"] = group_mass.candidate_probability/group_mass.control_probability
    for arm, policy in policies.items():
        counts = np.bincount(np.concatenate([np.asarray(s["draw_indices"], dtype=int) for s in policy["stages"].values()]), minlength=len(canonical))
        counted = canonical.assign(draws=counts).loc[canonical.target.eq(1)].groupby(["source", "split_group_id"]).draws.sum()
        group_mass = group_mass.merge(counted.rename(arm+"_realized_draws"), on=["source", "split_group_id"], validate="one_to_one")
    group_mass["realized_draw_ratio"] = [float(b/a) if a else None for a, b in zip(group_mass.control_realized_draws, group_mass.candidate_realized_draws)]
    group_mass["realized_draw_ratio"] = group_mass.realized_draw_ratio.astype(object).where(group_mass.realized_draw_ratio.notna(), None)
    guards = {"fitting_rows_only": True, "original_training_folds_only": True,
        "exact_fitting_oof_identity_and_labels": True, "positive_group_patient_unit_bijection": True,
        "oof_groups_do_not_cross_folds": True, "fixed_mean_bce_and_within_source_fold_rule": True,
        "all_negative_expected_probabilities_identical": bool(np.array_equal(control_p[targets == 0], candidate_p[targets == 0])),
        "source_class_masses_unchanged": bool(np.allclose(expected.groupby(["source", "target"]).control_probability.sum(),
            expected.groupby(["source", "target"]).candidate_probability.sum(), atol=1e-12, rtol=0)),
        "positive_expected_group_multiplier_at_most_two": bool(group_mass.expected_multiplier.le(2+1e-12).all()),
        "negative_draws_and_full_source_class_positions_preserved": all(all(value[k] for k in
            ("source_positions_identical", "class_positions_identical", "negative_positions_and_indices_identical")) for value in preservation.values())}
    if not all(guards.values()):
        raise AssertionError("Positive-tail audit integrity guard failed.")
    report = {"schema_version": 1, "training_only": True, "scored_or_calibration_data_used": False,
        "historical_fitting_oof_predictions_read": True, "model_outputs_read": True,
        "selection_calibration_or_scoring_predictions_read": False,
        "hypothesis": "Capped extra exposure to groups containing difficult held-out fitting melanomas may improve the low-positive tail and reduce false positives at preserved sensitivity. This is unproven.",
        "hypothesis_selection_context": "Selected after prior development outcomes were known. This new fixed weighting targets positive groups; earlier hard-negative, source-allocation and budget interventions did not test this factor.",
        "rule": {"positive_group": "Existing split_group_id; known patient where available, recorded lesion fallback otherwise.",
            "hardness": "Mean over positive recorded lesion IDs of -log(clip(OOF direct_probability,1e-7,1-1e-7)).",
            "epsilon": EPSILON, "fraction": SELECTED_FRACTION,
            "selection": "Within each source and OOF fold, select floor(0.20*positive_group_count) largest mean BCE; ties ascending split_group_id.",
            "selected_weight": 2, "other_weight": 1, "negative_weight": 1,
            "coverage_is_descriptive_not_a_performance_gate": True},
        "control_source_weights": source_weights, "candidate_source_weights": source_weights,
        "fitting_metadata_sha256": original.digest(canonical[list(original.METADATA_COLUMNS)].to_dict("records")),
        "fitting_role_identity_sha256": original.digest(base_fit[["source", "image_id", "original_fold", "study_role"]]
            .sort_values(["source", "image_id"]).to_dict("records")), "metadata_age_median": median,
        "positive_group_weights_content_sha256": original.digest(sampling.canonical_group_weights(canonical, groups).to_dict("records")),
        "selection_coverage": coverage, "positive_misses_by_group": group_errors.to_dict("records"),
        "oof_summary": {"recorded_ids": len(predictions), "positive_ids": int(predictions.target.sum()),
            "false_negative_ids": int(predictions.false_negative.sum()), "false_positive_ids": int(predictions.false_positive.sum()),
            "selected_false_negative_ids": int(positive.loc[positive.selected].false_negative.sum()),
            "new_thresholds_fitted": False}, "two_head_agreement": _two_head_agreement(predictions),
        "expected_group_exposure": group_mass.to_dict("records"),
        "expected_mass_summaries": {"all_classes": prior._unit_summaries(expected),
            "by_class": {str(target): prior._unit_summaries(part) for target, part in expected.groupby("target")},
            "by_source_class": [{"source": source, "target": int(target), **prior._unit_summaries(part)}
                for (source, target), part in expected.groupby(["source", "target"])]},
        "planned_schedule_exposure": planned, "planned_stage_quotas": stages,
        "schedule_preservation": preservation, "planned_budget": {"seed": 42, "head_epochs": 2,
            "fine_tune_epochs": 4, "steps_per_epoch": 1000, "batch_size": 4, "total_draws": 24000},
        "guards": guards,
        "prior_experiment_exclusions": ["SIIM diversity failed its original gates; no added data here.",
            "Capped OOF hard negatives failed; negative rows and their exact draw sequence remain unchanged here.",
            "Recorded-lesion and class-independent source allocation failed; original control source/class masses are retained.",
            "Fixed budget extension failed its inner gate; this study retains the original short budget.",
            "Frozen classifiers, diagnosis-derived scoring, fusion and ensembles do not establish a clean positive-group intervention; no score blend search is repeated."],
        "limitations": ["The 2x cap concerns expected group exposure, not a deterministic cap on realized random draws; both are reported separately.",
            "Positive group concentration increases and easy-positive exposure decreases; no new independent melanoma cases are created.",
            "HAM/BCN lack complete patient identities; DERM recorded lesion IDs are image proxies. Complete patient independence is not claimed.",
            "OOF models differ by fold and may have source-specific score scales; selection remains within each source/fold.",
            "Hardness can reflect mislabeled, atypical or technically difficult images. Labels are not changed or clinically re-adjudicated.",
            "Existing BCE already emphasizes misclassified positives. Capped exposure may fail, overfit noise or raise negative scores as well.",
            "Descriptive miss coverage is not independent confirmation and cannot select a threshold or relax the scored acceptance gates."]}
    return report, groups


def load_verified_evidence(manifest_path, oof_directory, verification_path):
    paths = [Path(x).resolve() for x in (manifest_path, oof_directory, verification_path)]
    manifest_path, oof_directory, verification_path = paths
    verified = json.loads(verification_path.read_text(encoding="utf-8"))
    if verified.get("status") != "passed" or verified.get("issues") != [] or not verified.get("checked_sha256"):
        raise ValueError("Original OOF study needs passed independent verification.")
    checked = {local_path(k): value for k, value in verified["checked_sha256"].items()}
    inputs = {str(verification_path): prior.sha256_file(verification_path)}
    def bound(path, verified_parent_sha256=None):
        path = Path(path).resolve()
        actual = prior.sha256_file(path)
        expected = checked.get(path) if verified_parent_sha256 is None else verified_parent_sha256
        if actual != expected or (path in checked and checked[path] != actual):
            raise ValueError("Original fitting evidence differs from prior independently checked hash: " + str(path))
        inputs[str(path)] = actual
        return path
    fit = previous.load_extended_fitting_metadata(bound(manifest_path))
    complete = json.loads(bound(oof_directory/"audit_complete.json").read_text(encoding="utf-8"))
    if complete.get("status") != "complete":
        raise ValueError("Original OOF audit is incomplete.")
    for name, mapping in (("audit_plan.json", "input_sha256"), ("fit_manifest.csv", "input_sha256"),
            ("oof_predictions.csv", "input_sha256"), ("oof_evidence.json", "input_sha256"),
            ("audited_lesions.csv", "outputs_sha256"), ("audit_report.json", "outputs_sha256")):
        path = bound(oof_directory/name)
        if complete.get(mapping, {}).get(name) != inputs[str(path)]:
            raise ValueError("OOF completion binding changed.")
    original_fit = pd.read_csv(oof_directory/"fit_manifest.csv", low_memory=False)
    if not original.canonical_frame(original_fit).equals(prior.fitting_frame(fit)):
        raise ValueError("Prior OOF fitting manifest differs from original study fitting rows.")
    oof = pd.read_csv(oof_directory/"oof_predictions.csv", low_memory=False)
    previous.oof_descriptions(fit, oof, pd.read_csv(oof_directory/"audited_lesions.csv", low_memory=False))
    old_report = json.loads((oof_directory/"audit_report.json").read_text(encoding="utf-8"))
    if any(old_report.get(k) is not False for k in ("labels_modified", "image_files_modified", "outer_validation_or_test_used")):
        raise ValueError("Original OOF audit boundary changed.")
    evidence = json.loads((oof_directory/"oof_evidence.json").read_text(encoding="utf-8"))
    if (evidence.get("prediction_provider") != "fresh_imagenet_b1_group_oof" or evidence.get("project_warm_start") is not False
            or evidence.get("audit_plan_sha256") != inputs[str(oof_directory/"audit_plan.json")]
            or len(evidence.get("folds", [])) != 2 or {x["fold"] for x in evidence["folds"]} != {0, 1}):
        raise ValueError("Original OOF fresh initialization or fixed fold evidence changed.")
    identity = fit[["source", "image_id", "lesion_id", "split_group_id", "target", "sha256"]]
    all_groups = set(fit.split_group_id)
    for spec in evidence["folds"]:
        role_frames = {}
        for role in ("training", "selection", "scored"):
            path = local_path(spec[role+"_manifest"], oof_directory)
            if not path.is_relative_to(oof_directory):
                raise ValueError("OOF fold evidence escapes its original fitting audit.")
            rows = pd.read_csv(bound(path), low_memory=False)
            match = rows[identity.columns].merge(identity, on=list(identity.columns), how="left", indicator=True, validate="one_to_one")
            if not match._merge.eq("both").all():
                raise ValueError("OOF fold contains nonfitting or changed rows.")
            role_frames[role] = rows
        sets = [set(rows.split_group_id) for rows in role_frames.values()]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)) or set.union(*sets) != all_groups:
            raise ValueError("OOF fitting/selection/held-out group exclusion failed.")
        if sum(len(rows) for rows in role_frames.values()) != len(fit):
            raise ValueError("OOF fitting image partition is incomplete.")
        if set(oof.loc[oof.oof_fold.eq(spec["fold"])].split_group_id) != sets[2]:
            raise ValueError("OOF prediction groups were not held out for their original model.")
        if spec.get("initialization") != "imagenet":
            raise ValueError("OOF model did not initialize from ImageNet.")
        for name, expected in ((spec["training_complete_path"], spec["training_complete_sha256"]),
                (f"fold_{spec['fold']}/oof/inference_complete.json", spec["oof_inference_complete_sha256"])):
            path = bound(local_path(name, oof_directory), expected)
            if inputs[str(path)] != expected:
                raise ValueError("Prior OOF completion evidence changed.")
    return fit, oof, inputs


def audit_files(manifest_path=DEFAULT_MANIFEST, oof_directory=DEFAULT_OOF, output_dir=DEFAULT_OUTPUT,
                verification_path=DEFAULT_VERIFICATION):
    manifest_path, oof_directory, output_dir = (Path(p).resolve() for p in (manifest_path, oof_directory, output_dir))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Existing positive-tail audit is preserved; output must be empty.")
    fit, oof, inputs = load_verified_evidence(manifest_path, oof_directory, verification_path)
    report, groups = derive_audit(fit, oof)
    if any(prior.sha256_file(Path(path)) != expected for path, expected in inputs.items()):
        raise ValueError("Fitting evidence changed during audit.")
    report["input"] = {"path": str(manifest_path), "sha256": inputs[str(manifest_path)],
        "row_filter": "study_role == fit and original_fold in [2,3,4]", "non_fitting_rows_used_for_statistics": False}
    report["inputs_sha256"] = inputs
    parent_path = oof_directory/"oof_evidence.json"
    proof = json.loads(parent_path.read_text(encoding="utf-8"))
    transitive = []
    for spec in proof["folds"]:
        for name, expected in ((spec["training_complete_path"], spec["training_complete_sha256"]),
                (f"fold_{spec['fold']}/oof/inference_complete.json", spec["oof_inference_complete_sha256"])):
            child = local_path(name, oof_directory)
            transitive.append({"parent_path": str(parent_path), "parent_sha256": inputs[str(parent_path)],
                "child_path": str(child), "expected_sha256": expected, "actual_sha256": inputs[str(child)]})
    report["original_oof_proof"] = {"independent_verification_path": str(Path(verification_path).resolve()),
        "independent_verification_sha256": inputs[str(Path(verification_path).resolve())],
        "transitive_completion_bindings": transitive,
        "scope": "Rechecked prior independently verified metadata and OOF probabilities, fitting-only fold exclusions, and child completion hashes bound by the verified OOF evidence. No original image or checkpoint tensor was reread."}
    report["code"] = {name: prior.sha256_file(ROOT/name) for name in ("positive_tail_audit.py", "positive_tail_sampling.py",
        "test_positive_tail_audit.py", "test_positive_tail_sampling.py", "controlled_sampling.py",
        "source_allocation_audit.py", "source_independence_audit.py", "write_source_allocation_report.py")}
    report["code_sha256"] = dict(report["code"])
    report["guards"].update(original_oof_completion_hashes_verified=True, original_fitting_oof_exclusion_proof_verified=True)
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    output_dir.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        (output_dir/name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    groups.to_csv(output_dir/"positive_group_weights.csv", index=False, lineterminator="\n")
    save("audit.json", report)
    save("control_source_weights.json", report["control_source_weights"])
    save("candidate_source_weights.json", report["candidate_source_weights"])
    outputs = {name: prior.sha256_file(output_dir/name) for name in
        ("audit.json", "positive_group_weights.csv", "control_source_weights.json", "candidate_source_weights.json")}
    complete = {"status": "complete_training_metadata_audit", "outputs_sha256": outputs, "files": outputs,
        "input_sha256": inputs[str(manifest_path)], "inputs_sha256": inputs,
        "fitting_metadata_sha256": report["fitting_metadata_sha256"], "training_launched": False,
        "input_images_read": False, "model_outputs_read": True, "historical_fitting_oof_predictions_read": True,
        "selection_calibration_or_scoring_predictions_read": False,
        "model_output_scope": "Previously verified original fitting-pool OOF probabilities only; no new thresholds or inference."}
    save("audit_complete.json", complete)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(audit_files(output_dir=args.output), indent=2))
