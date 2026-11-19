"""Training-only audit of source mass, with unchanged conditional sampling.

This file neither loads images nor reads calibration, scoring, or model outputs.
It compares two source-allocation estimands; it does not establish which is better.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import controlled_sampling as sampling


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "artifacts/training_error_study_20261104/data/base_training_manifest.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/source_allocation_20261106/audit"
FIT_COLUMNS = list(sampling.METADATA_COLUMNS) + ["original_fold", "study_role", "age_approx"]


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fitting_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Fail closed if a caller supplies anything other than original fitting rows."""
    if not {"study_role", "original_fold"}.issubset(frame.columns):
        raise ValueError("Fitting role and original fold are required.")
    if frame.empty or not frame.study_role.eq("fit").all():
        raise ValueError("Only study_role=fit rows may determine source allocation.")
    folds = pd.to_numeric(frame.original_fold, errors="raise")
    if not folds.isin([2, 3, 4]).all():
        raise ValueError("Fitting rows must remain in original training folds 2, 3, 4.")
    canonical = sampling.canonical_frame(frame)
    if canonical.groupby("split_group_id").source.nunique().gt(1).any():
        raise ValueError("A split group crosses data sources.")
    fold_frame = frame[["source", "image_id", "original_fold"]]
    joined = canonical.merge(fold_frame, on=["source", "image_id"], validate="one_to_one")
    if joined.groupby("split_group_id").original_fold.nunique().gt(1).any():
        raise ValueError("A fitting split group crosses original folds.")
    return canonical


def load_fitting_metadata(path: Path) -> pd.DataFrame:
    """Filter the supplied training manifest before computing any statistics.

    Other-role records occur in this file, but no values from them enter the audit.
    Only this CSV is parsed; no referenced image path is opened.
    """
    chunks = []
    for chunk in pd.read_csv(path, usecols=FIT_COLUMNS, chunksize=8192, low_memory=False,
                             dtype={"patient_id": "string"}):
        chunks.append(chunk.loc[chunk.study_role.eq("fit")].copy())
    result = pd.concat(chunks, ignore_index=True)
    fitting_frame(result)
    return result


def derive_lesion_source_weights(base_fit: pd.DataFrame) -> dict:
    canonical = fitting_frame(base_fit)
    weights = {}
    for target in (0, 1):
        counts = canonical.loc[canonical.target.eq(target)].groupby("source").lesion_id.nunique()
        if counts.empty:
            raise ValueError("Both fitting classes are required.")
        weights[str(target)] = {str(source): float(count / counts.sum())
                                for source, count in counts.items()}
    return weights


def _mass_summary(frame: pd.DataFrame, columns: list[str]) -> dict:
    masses = frame.groupby(columns, dropna=False)[["control_probability", "candidate_probability"]].sum()
    result = {"units": len(masses)}
    for arm in ("control", "candidate"):
        values = masses[f"{arm}_probability"].to_numpy()
        total = float(values.sum())
        conditional = values / total
        result[arm] = {"total_probability": total,
            "effective_units_conditional": float(1.0 / np.square(conditional).sum()),
            "maximum_unit_probability": float(values.max()),
            "minimum_unit_probability": float(values.min()),
            "maximum_unit_conditional_probability": float(conditional.max())}
    ratio = masses.candidate_probability / masses.control_probability
    result["candidate_to_control_ratio"] = {"minimum": float(ratio.min()),
        "median": float(ratio.median()), "maximum": float(ratio.max())}
    return result


def _unit_summaries(frame: pd.DataFrame) -> dict:
    return {"images": _mass_summary(frame, ["source", "image_id"]),
            "recorded_lesions": _mass_summary(frame, ["source", "lesion_id"]),
            "patient_units": _mass_summary(frame, ["patient_unit"])}


def derive_source_allocation(base_fit: pd.DataFrame, total_draws: int = 24000) -> dict:
    """Return deterministic allocation evidence; consumes fitting metadata only.

    The planned schedule uses the existing v1 policy with two head and four fine
    epochs, batch four, and a total draw budget divisible by 24. No optimizer runs.
    """
    if isinstance(total_draws, bool) or not isinstance(total_draws, int) or total_draws < 24 or total_draws % 24:
        raise ValueError("Total draw count must be a positive multiple of 24.")
    canonical = fitting_frame(base_fit)
    control = sampling.derive_base_source_weights(canonical)
    candidate = derive_lesion_source_weights(base_fit)
    control_p = sampling.expected_probabilities(canonical, control)
    candidate_p = sampling.expected_probabilities(canonical, candidate)
    expected = canonical.assign(control_probability=control_p, candidate_probability=candidate_p)
    expected["candidate_to_control_ratio"] = candidate_p / control_p

    counts, comparison = [], []
    for (target, source), group in expected.groupby(["target", "source"], sort=True):
        ratio = candidate[str(target)][source] / control[str(target)][source]
        # The only intervention is source mass. Conditional patient/lesion/photo
        # probabilities must agree to numerical precision within every stratum.
        if not np.allclose(group.candidate_to_control_ratio, ratio, atol=1e-12, rtol=1e-12):
            raise AssertionError("Conditional source/class sampling changed.")
        known = group.patient_id.notna()
        counts.append({"source": source, "target": int(target), "images": len(group),
            "recorded_lesion_ids": int(group.lesion_id.nunique()),
            "patient_units": int(group.patient_unit.nunique()),
            "known_patient_ids": int(group.loc[known, "patient_id"].nunique()),
            "images_with_known_patient": int(known.sum()), "images_missing_patient": int((~known).sum()),
            "known_patient_image_fraction": float(known.mean()),
            "lesion_ids_missing_patient": int(group.loc[~known, "lesion_id"].nunique()),
            "split_groups": int(group.split_group_id.nunique()),
            "recorded_lesion_is_image_proxy": source == "DERM12345"})
        class_mass = .25 if target else .75
        comparison.append({"source": source, "target": int(target),
            "control_probability_given_class": control[str(target)][source],
            "candidate_probability_given_class": candidate[str(target)][source],
            "source_mass_change_pp_within_class": 100.0 * (candidate[str(target)][source] - control[str(target)][source]),
            "candidate_to_control_expected_mass_ratio": float(ratio),
            "control_expected_draws_unrounded": float(total_draws * class_mass * control[str(target)][source]),
            "candidate_expected_draws_unrounded": float(total_draws * class_mass * candidate[str(target)][source]),
            "conditional_sampling_preserved": True})

    ages = pd.to_numeric(base_fit.get("age_approx", pd.Series(dtype=float)), errors="coerce").dropna()
    if ages.empty or not ages.between(0, 100).all():
        raise ValueError("A valid fitting-only age median is required for the unchanged v1 policy.")
    age_median = float(ages.median())
    planned, stage_quotas = {}, {}
    for arm, weights in (("control", control), ("candidate", candidate)):
        policy = sampling.make_policy(canonical, weights, seed=42, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=total_draws // 24, batch_size=4, metadata_age_median=age_median)
        planned[arm] = sampling.exposure_report(canonical, policy)
        stage_quotas[arm] = {}
        for stage, spec in policy["stages"].items():
            draws = canonical.iloc[spec["draw_indices"]]
            quotas = draws.groupby(["target", "source"]).size().rename("draws").reset_index()
            stage_quotas[arm][stage] = quotas.to_dict("records")
        for row in comparison:
            table = planned[arm]["class_source"]
            row[f"{arm}_planned_draws"] = next(x["draws"] for x in table
                if x["source"] == row["source"] and x["target"] == row["target"])

    summary = {"all_classes": _unit_summaries(expected),
        "by_class": {str(target): _unit_summaries(group)
                     for target, group in expected.groupby("target", sort=True)},
        "by_source_class": [{"source": source, "target": int(target), **_unit_summaries(group)}
                            for (source, target), group in expected.groupby(["source", "target"], sort=True)]}
    guards = {"fitting_rows_only": True, "original_training_folds_only": True,
        "known_patients_and_recorded_lesions_do_not_cross_fit_groups": True,
        "no_fit_group_crosses_original_fold": True,
        "explicit_binary_labels_and_auxiliary_masks_valid": True,
        "same_images_labels_and_groups_both_arms": True,
        "source_class_conditional_patient_lesion_photo_distribution_unchanged": True,
        "melanoma_mass_25_percent_both_arms": bool(np.isclose(control_p[canonical.target.eq(1)].sum(), .25)
            and np.isclose(candidate_p[canonical.target.eq(1)].sum(), .25))}
    if not all(guards.values()):
        raise AssertionError("Source allocation audit guard failed.")
    return {"schema_version": 1, "training_only": True, "scored_or_calibration_data_used": False,
        "scope": "Fitting metadata only; no images, predictions, selection, calibration or scored cohorts inspected.",
        "hypothesis": "Using one recorded-lesion counting basis for source mass may improve specificity at preserved melanoma sensitivity compared with source masses based on mixed known-patient and lesion-fallback counts. This is unproven.",
        "intervention": "Change source probabilities conditional on binary class only; preserve 25% melanoma and patient-uniform then lesion-uniform then photo-uniform sampling inside each source/class.",
        "control_source_weights": control, "candidate_source_weights": candidate,
        "fitting_metadata_sha256": sampling.digest(canonical[list(sampling.METADATA_COLUMNS)].to_dict("records")),
        "fitting_role_identity_sha256": sampling.digest(base_fit[["source", "image_id", "original_fold", "study_role"]]
            .sort_values(["source", "image_id"]).to_dict("records")),
        "metadata_age_median": age_median, "source_class_counts": counts,
        "source_mass_comparison": comparison, "expected_mass_summaries": summary,
        "planned_schedule_exposure": planned, "planned_stage_quotas": stage_quotas,
        "planned_budget": {"seed": 42, "head_epochs": 2, "fine_tune_epochs": 4,
            "steps_per_epoch": total_draws // 24, "batch_size": 4, "total_draws": total_draws},
        "guards": guards, "limitations": [
            "HAM/BCN patient identities are incomplete; a lesion fallback is not a known independent patient.",
            "DERM recorded lesion IDs are image proxies. A common recorded-ID counting basis is not a biological lesion or patient census.",
            "Source masses are research design choices, not measured clinical source prevalences or correction of a proven implementation bug.",
            "The candidate increases DERM patient exposure and decreases some other-source exposure; global patient equality and unchanged melanoma source exposure are not claimed.",
            "Uniform conditional patient/lesion/photo selection does not remove acquisition shortcuts or establish cross-source patient independence.",
            "Training-only allocation statistics do not establish predictive improvement; independent model-selection, calibration and scoring rules are still required.",
            "Within-fit guards cannot verify independence from other roles; the study driver must bind the existing audited partitions without changing them.",
            "Effective units summarize probability concentration, not a count of statistically independent patients." ]}


def audit_files(manifest_path: Path = DEFAULT_MANIFEST, output_dir: Path = DEFAULT_OUTPUT) -> dict:
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Audit output must be empty; existing artifacts are preserved.")
    before = sha256_file(manifest_path)
    frame = load_fitting_metadata(manifest_path)
    audit = derive_source_allocation(frame)
    if sha256_file(manifest_path) != before:
        raise RuntimeError("Input manifest changed during audit.")
    audit["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    audit["input"] = {"path": str(manifest_path), "sha256": before,
        "row_filter": "study_role == fit; original_fold in [2, 3, 4]",
        "non_fitting_rows_used_for_statistics": False}
    audit["code"] = {str(path.name): sha256_file(path) for path in
        (Path(__file__), Path(sampling.__file__), ROOT / "test_source_allocation_audit.py")}
    output_dir.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        (output_dir / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    save("source_allocation_audit.json", audit)
    save("control_source_weights.json", audit["control_source_weights"])
    save("candidate_source_weights.json", audit["candidate_source_weights"])
    canonical = fitting_frame(frame)
    p0 = sampling.expected_probabilities(canonical, audit["control_source_weights"])
    p1 = sampling.expected_probabilities(canonical, audit["candidate_source_weights"])
    exposure = canonical[["source", "image_id", "lesion_id", "patient_unit", "target"]].copy()
    exposure["control_probability"], exposure["candidate_probability"] = p0, p1
    exposure["candidate_to_control_ratio"] = p1 / p0
    exposure.to_csv(output_dir / "fit_expected_exposure.csv", index=False, lineterminator="\n")
    files = {name: sha256_file(output_dir / name) for name in (
        "source_allocation_audit.json", "control_source_weights.json", "candidate_source_weights.json", "fit_expected_exposure.csv")}
    completion = {"status": "complete_training_metadata_audit", "files": files, "outputs_sha256": files,
        "input_sha256": before, "fitting_metadata_sha256": audit["fitting_metadata_sha256"],
        "training_launched": False, "model_outputs_read": False, "input_images_read": False}
    save("audit_complete.json", completion)
    return completion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(audit_files(args.manifest, args.output), indent=2))
