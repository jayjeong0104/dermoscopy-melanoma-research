"""Immutable training-only audit for class-independent source allocation.

No images, model-selection cohorts, calibration cohorts or scored cohorts are
read. Historical fitting-pool OOF predictions supply descriptive error tables;
they do not determine numerical candidate weights or new thresholds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import controlled_sampling as sampling
import source_allocation_audit as prior


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = prior.DEFAULT_MANIFEST
DEFAULT_OOF = ROOT / "artifacts/training_error_study_20261104/audit"
DEFAULT_OUTPUT = ROOT / "artifacts/source_independence_20261106/audit"
COMMON_DIAGNOSES = {"AK", "BCC", "BKL", "DF", "NV", "VASC"}
OOF_KEYS = ["source", "lesion_id", "split_group_id", "target", "diagnosis", "diagnosis_label_available"]


def derive_class_independent_source_weights(base_fit: pd.DataFrame) -> dict:
    canonical = prior.fitting_frame(base_fit)
    control = sampling.derive_base_source_weights(canonical)
    if set(control["0"]) != set(control["1"]):
        raise ValueError("Each base source must contain both fitting classes.")
    marginal = {source: .75 * control["0"][source] + .25 * control["1"][source]
                for source in sorted(control["0"])}
    return {"0": dict(marginal), "1": dict(marginal)}


def source_label_descriptives(rows: list[dict]) -> dict:
    """Source-only discrimination of scheduled draw labels, not model accuracy."""
    sources = sorted({row["source"] for row in rows})
    if len(rows) != 2 * len(sources):
        raise ValueError("Exactly one nonnegative draw count per source and class is required.")
    records, labels, scores, weights = [], [], [], []
    for source in sources:
        counts = {}
        for target in (0, 1):
            matches = [row for row in rows if row["source"] == source and row["target"] == target]
            if len(matches) != 1:
                raise ValueError("Missing or duplicate source/class count.")
            value = float(matches[0]["draws"])
            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid source/class count.")
            counts[target] = value
        total = counts[0] + counts[1]
        if total <= 0:
            raise ValueError("A source has no scheduled draws.")
        probability = counts[1] / total
        records.append({"source": source, "negative_draws": counts[0], "melanoma_draws": counts[1],
            "total_draws": total, "p_melanoma_given_source": probability})
        labels.extend([0, 1])
        # Suppress floating-point ordering among mathematically equal priors.
        scores.extend([round(probability, 12)] * 2)
        weights.extend([counts[0], counts[1]])
    total = sum(weights)
    prevalence = sum(weight for label, weight in zip(labels, weights) if label) / total
    if not 0 < prevalence < 1:
        raise ValueError("Both classes must have nonzero scheduled mass.")
    information = 0.
    for row in records:
        ps = row["total_draws"] / total
        for target, key in ((0, "negative_draws"), (1, "melanoma_draws")):
            joint = row[key] / total
            if joint:
                py = prevalence if target else 1 - prevalence
                information += joint * np.log2(joint / (ps * py))
    return {"source_rows": records, "melanoma_prevalence": prevalence,
        "source_only_roc_auc": float(roc_auc_score(labels, scores, sample_weight=weights)),
        "source_only_ap": float(average_precision_score(labels, scores, sample_weight=weights)),
        "mutual_information_bits": float(max(0., information)),
        "interpretation": "Descriptive discrimination of training draw labels by source alone; not held-out model metrics, clinical probabilities, or proof of a learned shortcut."}


def derive_source_independence(base_fit: pd.DataFrame, total_draws: int = 24000) -> dict:
    base = prior.derive_source_allocation(base_fit, total_draws)
    canonical = prior.fitting_frame(base_fit)
    control = base["control_source_weights"]
    candidate = derive_class_independent_source_weights(base_fit)
    p0 = sampling.expected_probabilities(canonical, control)
    p1 = sampling.expected_probabilities(canonical, candidate)
    working = canonical.assign(control_probability=p0, candidate_probability=p1)
    planned, stage_quotas = {}, {}
    for arm, weights in (("control", control), ("candidate", candidate)):
        policy = sampling.make_policy(canonical, weights, seed=42, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=total_draws // 24, batch_size=4, metadata_age_median=base["metadata_age_median"])
        planned[arm] = sampling.exposure_report(canonical, policy)
        stage_quotas[arm] = {}
        for stage, spec in policy["stages"].items():
            selected = canonical.iloc[spec["draw_indices"]]
            stage_quotas[arm][stage] = selected.groupby(["target", "source"]).size().rename("draws").reset_index().to_dict("records")
    comparison = []
    for (target, source), group in working.groupby(["target", "source"], sort=True):
        ratio = candidate[str(target)][source] / control[str(target)][source]
        if not np.allclose(group.candidate_probability / group.control_probability, ratio, atol=1e-12, rtol=1e-12):
            raise AssertionError("Conditional patient/lesion/photo probabilities changed.")
        row = {"source": source, "target": int(target),
            "control_probability_given_class": control[str(target)][source],
            "candidate_probability_given_class": candidate[str(target)][source],
            "candidate_to_control_expected_mass_ratio": float(ratio),
            "source_mass_change_pp_within_class": 100 * (candidate[str(target)][source] - control[str(target)][source]),
            "conditional_sampling_preserved": True}
        for arm, weights in (("control", control), ("candidate", candidate)):
            row[arm + "_expected_draws_unrounded"] = total_draws * (.25 if target else .75) * weights[str(target)][source]
            row[arm + "_planned_draws"] = next(r["draws"] for r in planned[arm]["class_source"]
                if r["target"] == target and r["source"] == source)
        comparison.append(row)
    marginal = []
    for source in sorted(canonical.source.unique()):
        expected0 = .75 * control["0"][source] + .25 * control["1"][source]
        expected1 = .75 * candidate["0"][source] + .25 * candidate["1"][source]
        totals = {arm: sum(row["draws"] for row in planned[arm]["class_source"] if row["source"] == source)
                  for arm in ("control", "candidate")}
        if not np.isclose(expected0, expected1, rtol=0, atol=1e-12):
            raise AssertionError("Expected overall source mass changed.")
        stage_changes = {stage: sum(row["draws"] for row in stage_quotas["candidate"][stage] if row["source"] == source)
            - sum(row["draws"] for row in stage_quotas["control"][stage] if row["source"] == source)
            for stage in ("head", "finetune")}
        marginal.append({"source": source, "control_expected_source_probability": expected0,
            "candidate_expected_source_probability": expected1, "control_actual_draws": totals["control"],
            "candidate_actual_draws": totals["candidate"],
            "actual_draw_difference": totals["candidate"] - totals["control"], "stage_draw_differences": stage_changes})
    summaries = {"all_classes": prior._unit_summaries(working),
        "by_class": {str(target): prior._unit_summaries(group) for target, group in working.groupby("target", sort=True)},
        "by_source_class": [{"source": source, "target": int(target), **prior._unit_summaries(group)}
            for (source, target), group in working.groupby(["source", "target"], sort=True)]}
    association = {arm: source_label_descriptives(planned[arm]["class_source"]) for arm in ("control", "candidate")}
    association["historical_recorded_lesion_allocation"] = source_label_descriptives(base["planned_schedule_exposure"]["candidate"]["class_source"])
    ideal_rows = [{"source": source, "target": target, "draws": total_draws * class_mass * candidate[str(target)][source]}
                  for target, class_mass in ((0, .75), (1, .25)) for source in candidate[str(target)]]
    association["candidate_expected_without_integer_rounding"] = source_label_descriptives(ideal_rows)
    guards = dict(base["guards"])
    guards.update({"candidate_source_weights_identical_across_classes": candidate["0"] == candidate["1"],
        "candidate_expected_source_marginal_preserved": True,
        "candidate_expected_melanoma_probability_each_source_25_percent": all(np.isclose(
            .25 * candidate["1"][source] / row["candidate_expected_source_probability"], .25, atol=1e-12)
            for row in marginal for source in [row["source"]]),
        "candidate_weights_derived_from_fit_counts_without_predictions": True})
    if not all(value is True for value in guards.values()):
        raise AssertionError("Source-independence guard failed.")
    return {"schema_version": 1, "training_only": True, "scored_or_calibration_data_used": False,
        "scope": "Fitting metadata and previously completed fitting-pool OOF descriptions only; no new images, model selection, calibration or scored-cohort predictions read.",
        "hypothesis": "Removing source-label association from training draws, while preserving expected total source exposure and conditional patient/lesion/photo sampling, may reduce false alarms at preserved melanoma sensitivity. This is unproven.",
        "hypothesis_selection_context": "This hypothesis follows already inspected development outcomes. Numerical source weights use fitting counts only; historical development selection is not erased.",
        "candidate_rule": "For every source s, m(s)=0.75*control_w0(s)+0.25*control_w1(s); set candidate_w0(s)=candidate_w1(s)=m(s).",
        "control_source_weights": control, "candidate_source_weights": candidate,
        "fitting_metadata_sha256": base["fitting_metadata_sha256"],
        "fitting_role_identity_sha256": base["fitting_role_identity_sha256"],
        "metadata_age_median": base["metadata_age_median"], "source_class_counts": base["source_class_counts"],
        "source_mass_comparison": comparison, "expected_mass_summaries": summaries,
        "source_label_association": association, "expected_source_marginal_preservation": marginal,
        "planned_schedule_exposure": planned, "planned_stage_quotas": stage_quotas,
        "planned_budget": base["planned_budget"], "guards": guards,
        "rounding_disclosure": "Expected source marginals are exactly preserved. V1 largest-remainder source quotas are assigned separately by class and stage, so realized total source counts can differ by integer rounding. Every stage quota and realized difference is reported; weights are not adjusted to observed outcomes.",
        "limitations": base["limitations"][:3] + [
            "Within-source melanoma fractions are exactly 25% in expectation, with reported integer schedule rounding; real clinical melanoma prevalence is not assumed to be 25%.",
            "Class-independent source sampling removes one constructed training association; diagnosis mix, image acquisition and morphology can remain associated with source.",
            "Conditional patient/lesion/photo distributions are unchanged, but class-conditional source exposure and individual patient mass can change.",
            "A source-only sampler AUC or mutual information is not a fitted image model's clinical discrimination or proof that it used the shortcut.",
            "Prior OOF models differ from the final comparison and used inner selection thresholds; their error rates are descriptive, not independent confirmation.",
            "No uncertain label is clinically re-adjudicated or changed; unspecified diagnostic-verification metadata is not evidence of biopsy confirmation.",
            "Only a new bounded matched evaluation can determine whether this intervention helps without source-level regression." ]}


def metadata_description(base_fit: pd.DataFrame) -> dict:
    canonical = prior.fitting_frame(base_fit)
    required = {"age_approx", "sex", "anatom_site_general", "diagnosis_method"}
    if not required <= set(base_fit):
        raise ValueError("Extended fitting metadata are required for missingness audit.")
    counts, missing = [], []
    for (source, diagnosis), group in base_fit.groupby(["source", "diagnosis"], sort=True):
        counts.append({"source": source, "diagnosis": diagnosis, "images": len(group),
                       "recorded_lesion_ids": int(group.lesion_id.nunique())})
    for source, group in base_fit.groupby("source", sort=True):
        record = {"source": source, "images": len(group), "recorded_lesion_ids": int(group.lesion_id.nunique())}
        for field in ("patient_id", "age_approx", "sex", "anatom_site_general", "diagnosis_method"):
            text = group[field].astype("string").fillna("").str.strip().str.lower()
            missing_tokens = {"", "none", "nan", "null", "unknown"}
            if field == "diagnosis_method":
                missing_tokens.add("unspecified")
            record[field + "_missing_or_unspecified_fraction"] = float(text.isin(missing_tokens).mean())
        record["diagnosis_method_counts"] = {str(k): int(v) for k, v in group.diagnosis_method.fillna("<missing>").value_counts().sort_index().items()}
        record["auxiliary_diagnosis_unavailable_images"] = int(group.diagnosis_label_available.eq(0).sum())
        missing.append(record)
    return {"images": len(canonical), "recorded_lesion_ids": len(canonical[["source", "lesion_id"]].drop_duplicates()),
        "mapping_disagreements": int(canonical.target.ne(canonical.diagnosis.eq("MEL").astype(int)).sum()),
        "source_diagnosis_counts": counts, "source_missingness": missing,
        "metadata_input_policy": "The matched image-only risk recipe masks metadata for all sources; observed demographic missingness is not directly supplied as a source-specific metadata input.",
        "label_caveat": "Consistent mappings validate encoding, not clinical correctness of every source label."}


def oof_descriptions(base_fit: pd.DataFrame, oof: pd.DataFrame, audited: pd.DataFrame) -> dict:
    canonical = prior.fitting_frame(base_fit)
    expected = canonical[OOF_KEYS].drop_duplicates().sort_values(["source", "lesion_id"]).reset_index(drop=True)
    required = set(OOF_KEYS + ["direct_probability", "oof_fold", "audit_threshold", "prediction", "study_role"])
    if not required <= set(oof) or not set(OOF_KEYS + ["false_positive", "false_negative"]) <= set(audited):
        raise ValueError("OOF evidence lacks required identities or predictions.")
    if not oof.study_role.eq("audit_oof").all() or set(oof.oof_fold) != {0, 1}:
        raise ValueError("Only the two original fitting-pool OOF folds are permitted.")
    ordered = oof.sort_values(["source", "lesion_id"]).reset_index(drop=True)
    described = audited.sort_values(["source", "lesion_id"]).reset_index(drop=True)
    if ordered.duplicated(["source", "lesion_id"]).any() or described.duplicated(["source", "lesion_id"]).any():
        raise ValueError("OOF lesion identities are duplicated.")
    for frame in (ordered, described):
        try:
            pd.testing.assert_frame_equal(frame[OOF_KEYS], expected, check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError("OOF evidence is not exactly the original fitting identity/label set.") from error
    if ordered.groupby("split_group_id").oof_fold.nunique().ne(1).any():
        raise ValueError("A known fitting group crosses OOF folds.")
    for name in ("direct_probability", "audit_threshold"):
        values = pd.to_numeric(ordered[name], errors="raise")
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError("Invalid saved OOF probabilities or thresholds.")
    if ordered.groupby("oof_fold").audit_threshold.nunique().ne(1).any():
        raise ValueError("OOF fold has multiple descriptive thresholds.")
    prediction = (ordered.direct_probability >= ordered.audit_threshold).astype(int)
    if not prediction.eq(ordered.prediction).all():
        raise ValueError("Saved OOF predictions disagree with their historical threshold.")
    for name in ("direct_probability", "audit_threshold", "prediction", "oof_fold"):
        if name not in described or not np.array_equal(ordered[name].to_numpy(), described[name].to_numpy()):
            raise ValueError("Audited lesion values differ from original OOF predictions.")
    ordered["false_positive"] = ordered.target.eq(0) & prediction.eq(1)
    ordered["false_negative"] = ordered.target.eq(1) & prediction.eq(0)
    for name in ("false_positive", "false_negative"):
        if not described[name].isin([True, False]).all() or not np.array_equal(ordered[name].to_numpy(), described[name].to_numpy()):
            raise ValueError("Saved OOF error flags differ.")
    source_fold_diagnosis, source_fold_scores = [], []
    for (fold, source, diagnosis), group in ordered.groupby(["oof_fold", "source", "diagnosis"], sort=True):
        negative, positive = int(group.target.eq(0).sum()), int(group.target.eq(1).sum())
        source_fold_diagnosis.append({"fold": int(fold), "source": source, "diagnosis": diagnosis, "recorded_ids": len(group),
            "negative_ids": negative, "positive_ids": positive, "false_positives": int(group.false_positive.sum()),
            "false_negatives": int(group.false_negative.sum()),
            "false_positive_rate": float(group.false_positive.sum() / negative) if negative else None,
            "sensitivity": float(1 - group.false_negative.sum() / positive) if positive else None})
    for (fold, source, target), group in ordered.groupby(["oof_fold", "source", "target"], sort=True):
        source_fold_scores.append({"fold": int(fold), "source": source, "target": int(target), "recorded_ids": len(group),
            "mean_probability": float(group.direct_probability.mean()), "median_probability": float(group.direct_probability.median()),
            "q10_probability": float(group.direct_probability.quantile(.1)), "q90_probability": float(group.direct_probability.quantile(.9)),
            "historical_audit_threshold": float(group.audit_threshold.iloc[0]), "flagged_fraction": float(group.prediction.mean())})
    negative = ordered.loc[ordered.target.eq(0)].copy()
    common = set.intersection(*(set(group.diagnosis) for _, group in negative.groupby("source")))
    if not common:
        raise ValueError("No shared negative diagnoses for descriptive standardization.")
    common_rows = negative.loc[negative.diagnosis.isin(common)]
    pooled_weights = {str(k): float(v) for k, v in common_rows.diagnosis.value_counts(normalize=True).sort_index().items()}
    standard = []
    for source, group in common_rows.groupby("source", sort=True):
        rates = group.groupby("diagnosis").false_positive.mean()
        standard.append({"source": source, "support": len(group), "raw_fpr": float(group.false_positive.mean()),
            "standardized_fpr": float(sum(pooled_weights[d] * rates[d] for d in sorted(common)))})
    return {"diagnosis_standardization": {"common_diagnoses": sorted(common), "pooled_diagnosis_weights": pooled_weights,
        "by_source": standard,
        "interpretation": "Direct descriptive standardization of existing fitting-pool OOF negative error rates. It controls recorded diagnosis proportions only, not morphology, acquisition, labeling quality or patients; it does not prove source shortcuts. OOF models and thresholds differ by fold."},
        "oof_source_fold_diagnosis": source_fold_diagnosis, "oof_source_fold_scores": source_fold_scores,
        "oof_summary": {"recorded_ids": len(ordered), "positive_ids": int(ordered.target.sum()),
            "false_positives": int(ordered.false_positive.sum()), "false_negatives": int(ordered.false_negative.sum()),
            "new_thresholds_fitted": False, "candidate_weights_use_predictions": False,
            "scope": "Exactly original fitting-pool lesion identities; previously stored fold thresholds unchanged."}}


def load_extended_fitting_metadata(path: Path) -> pd.DataFrame:
    rows = [chunk.loc[chunk.study_role.eq("fit")].copy() for chunk in
            pd.read_csv(path, chunksize=8192, low_memory=False, dtype={"patient_id": "string"})]
    frame = pd.concat(rows, ignore_index=True)
    prior.fitting_frame(frame)
    return frame


def audit_files(manifest_path=DEFAULT_MANIFEST, oof_directory=DEFAULT_OOF, output_dir=DEFAULT_OUTPUT):
    manifest_path, oof_directory, output_dir = (Path(value).resolve() for value in (manifest_path, oof_directory, output_dir))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Existing source-independence audit is preserved; output must be empty.")
    inputs = {str(manifest_path): prior.sha256_file(manifest_path)}
    fit = load_extended_fitting_metadata(manifest_path)
    report = derive_source_independence(fit)
    report["metadata_audit"] = metadata_description(fit)
    completion_path = oof_directory / "audit_complete.json"
    inputs[str(completion_path)] = prior.sha256_file(completion_path)
    completed = json.loads(completion_path.read_text(encoding="utf-8"))
    if completed.get("status") != "complete":
        raise ValueError("Original fitting-pool OOF audit is incomplete.")
    for name, mapping in (("oof_predictions.csv", "input_sha256"), ("audited_lesions.csv", "outputs_sha256"),
                          ("audit_report.json", "outputs_sha256")):
        path = oof_directory / name
        actual = prior.sha256_file(path)
        if completed.get(mapping, {}).get(name) != actual:
            raise ValueError("Historical OOF artifact differs from its completed audit binding.")
        inputs[str(path)] = actual
    historical = json.loads((oof_directory / "audit_report.json").read_text(encoding="utf-8"))
    if any(historical.get(key) is not False for key in ("labels_modified", "image_files_modified", "outer_validation_or_test_used")):
        raise ValueError("Historical OOF audit boundary or label policy differs.")
    report.update(oof_descriptions(fit, pd.read_csv(oof_directory / "oof_predictions.csv"),
                                  pd.read_csv(oof_directory / "audited_lesions.csv")))
    if set(report["diagnosis_standardization"]["common_diagnoses"]) != COMMON_DIAGNOSES:
        raise ValueError("Expected six shared source diagnosis categories changed.")
    report["guards"].update({"historical_oof_is_exact_original_fitting_identity_set": True,
        "historical_oof_thresholds_unchanged": True, "historical_oof_completion_hashes_verified": True})
    if any(prior.sha256_file(Path(path)) != sha for path, sha in inputs.items()):
        raise RuntimeError("Input evidence changed during audit.")
    report["input"] = {"path": str(manifest_path), "sha256": inputs[str(manifest_path)],
        "row_filter": "study_role == fit; original_fold in [2, 3, 4]", "non_fitting_rows_used_for_statistics": False}
    report["inputs_sha256"] = inputs
    report["code_sha256"] = {path.name: prior.sha256_file(path) for path in
        (Path(__file__), ROOT / "test_source_independence_audit.py", Path(prior.__file__), Path(sampling.__file__))}
    report["code"] = dict(report["code_sha256"])
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    output_dir.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        (output_dir / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    save("source_independence_audit.json", report)
    save("control_source_weights.json", report["control_source_weights"])
    save("candidate_source_weights.json", report["candidate_source_weights"])
    canonical = prior.fitting_frame(fit)
    p0 = sampling.expected_probabilities(canonical, report["control_source_weights"])
    p1 = sampling.expected_probabilities(canonical, report["candidate_source_weights"])
    exposure = canonical[["source", "image_id", "lesion_id", "patient_unit", "target"]].copy()
    exposure["control_probability"], exposure["candidate_probability"] = p0, p1
    exposure["candidate_to_control_ratio"] = p1 / p0
    exposure.to_csv(output_dir / "fit_expected_exposure.csv", index=False, lineterminator="\n")
    hashes = {name: prior.sha256_file(output_dir / name) for name in ("source_independence_audit.json",
        "control_source_weights.json", "candidate_source_weights.json", "fit_expected_exposure.csv")}
    complete = {"status": "complete_training_metadata_audit", "files": hashes, "outputs_sha256": hashes,
        "input_sha256": inputs[str(manifest_path)], "inputs_sha256": inputs,
        "fitting_metadata_sha256": report["fitting_metadata_sha256"], "training_launched": False,
        "input_images_read": False, "selection_calibration_or_scoring_predictions_read": False,
        "historical_fitting_oof_predictions_read": True, "model_outputs_read": True,
        "model_output_scope": "Previously saved original fitting-pool OOF predictions only."}
    save("audit_complete.json", complete)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--oof-directory", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(audit_files(args.manifest, args.oof_directory, args.output), indent=2))
