"""Prepare a separate, integrity-verified SIIM diversity development experiment.

Original images, manifests and fold files are read only. Original validation is
excluded from trainer manifests; original test is retained as metadata only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from artifact_io import atomic_output, save_csv
from prepare_siim_isic2020 import map_diagnosis, SOURCE

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "artifacts/siim_diversity_20261104/data"
INPUTS = {
    "base": ROOT / "artifacts/pipeline_review_20261005/clean_melanoma_manifest.csv",
    "base_folds": ROOT / "data/combined_ham_bcn_derm12345/grouped_folds.csv",
    "retained": ROOT / "data/combined_ham_bcn_derm12345_siim2020/combined_manifest.csv",
    "siim_cache": ROOT / "data/combined_ham_bcn_derm12345_siim2020/siim_integrity_cache.csv",
    "official": ROOT / "data/siim_isic2020/ISIC_2020_Training_GroundTruth_v2.csv",
    "official_duplicates": ROOT / "data/siim_isic2020/ISIC_2020_Training_Duplicates.csv",
    "siim_folds": ROOT / "data/combined_ham_bcn_derm12345_siim2020/training_folds.csv",
}
CODE = ("prepare_siim_diversity.py", "prepare_siim_isic2020.py", "artifact_io.py")
IDENTITY = ("source", "image_id", "lesion_id", "split_group_id", "sha256")
REQUIRED = (*IDENTITY, "image_path", "target", "diagnosis", "diagnosis_label_available", "width", "height", "file_size")


def now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(value, path):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def runtime_path(value):
    value = str(value)
    if os.name == "nt":
        match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", value)
        return Path(match.group(1).upper() + ":/" + match.group(2)) if match else Path(value)
    match = re.match(r"^([a-zA-Z]):[\\/](.*)$", value)
    return Path("/mnt/" + match.group(1).lower() + "/" + match.group(2).replace("\\", "/")) if match else Path(value)


def validate_frame(frame, name):
    if set(REQUIRED) - set(frame) or frame[list(REQUIRED)].isna().any().any():
        raise ValueError(f"{name}: incomplete identities/labels/integrity metadata.")
    if frame.duplicated(["source", "image_id"]).any() or frame.sha256.duplicated().any():
        raise ValueError(f"{name}: duplicate image identities or exact hashes.")
    for column in ("target", "diagnosis_label_available"):
        if not pd.to_numeric(frame[column], errors="raise").isin([0, 1]).all():
            raise ValueError(f"{name}: {column} must be binary before integer conversion.")
    if not frame.target.eq(frame.diagnosis.eq("MEL").astype(int)).all():
        raise ValueError(f"{name}: melanoma targets disagree with diagnosis.")
    if not frame.diagnosis_label_available.eq(frame.diagnosis.ne("UNKNOWN").astype(int)).all():
        raise ValueError(f"{name}: unknown diagnosis supervision is inconsistent.")
    if not frame.sha256.astype(str).str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError(f"{name}: invalid SHA256 metadata.")
    if frame.groupby("lesion_id").target.nunique().max() > 1:
        raise ValueError(f"{name}: conflicting lesion targets.")


def clean_siim_rows(retained, official):
    """Re-derive supervision from original labels without reusing legacy base rows."""
    frame = retained.loc[retained.source.eq(SOURCE)].copy()
    if frame.empty or official.image_name.duplicated().any():
        raise ValueError("Missing SIIM rows or duplicate original image IDs.")
    target = pd.to_numeric(official.target, errors="raise")
    if not target.isin([0, 1]).all():
        raise ValueError("Original SIIM target must be binary before integer conversion.")
    if not target.eq(official.diagnosis.str.strip().str.lower().eq("melanoma").astype(int)).all():
        raise ValueError("Original SIIM diagnosis and target disagree.")
    if official[["patient_id", "lesion_id"]].isna().any().any():
        raise ValueError("Original SIIM patient/lesion identity is missing.")
    index = official.set_index("image_name")
    if not set(frame.image_id).issubset(index.index):
        raise ValueError("Retained SIIM image is absent from original ground truth.")
    raw = index.loc[frame.image_id].reset_index()
    for column, expected in {
        "patient_id": SOURCE + "::" + raw.patient_id.astype(str),
        "split_group_id": SOURCE + "::" + raw.patient_id.astype(str),
        "lesion_id": SOURCE + "::" + raw.lesion_id.astype(str),
        "source_lesion_id": raw.lesion_id.astype(str),
    }.items():
        if not np.array_equal(frame[column].astype(str).to_numpy(), expected.to_numpy()):
            raise ValueError(f"Retained SIIM {column} disagrees with original identity.")
    mapped = raw.diagnosis.map(map_diagnosis)
    expected_diagnosis = mapped.map(lambda pair: pair[0])
    expected_mask = mapped.map(lambda pair: pair[1])
    if not np.array_equal(frame.diagnosis.to_numpy(), expected_diagnosis.to_numpy()):
        raise ValueError("Retained SIIM diagnosis mapping changed.")
    if not np.array_equal(frame.diagnosis_label_available.to_numpy(), expected_mask.to_numpy()):
        raise ValueError("Retained SIIM diagnosis mask changed.")
    if not np.array_equal(frame.melanoma_target.to_numpy(), raw.target.to_numpy()):
        raise ValueError("Retained SIIM binary target disagrees with original labels.")
    frame["target"] = raw.target.to_numpy(dtype="int32")
    frame["melanoma_label"] = frame.target
    frame["target_name"] = np.where(frame.target.eq(1), "melanoma", "not_melanoma")
    frame["original_siim_diagnosis"] = raw.diagnosis.to_numpy()
    frame["source_patient_id"] = raw.patient_id.to_numpy()
    # Do not invent an independent biopsy-confirmation field from the binary label.
    frame["diagnosis_method_original"] = frame.diagnosis_method
    frame["diagnosis_method"] = "official_challenge_ground_truth"
    validate_frame(frame, "SIIM")
    return frame


def partition_groups(base, base_folds, siim, siim_folds, seed=20261104,
                     selection_fraction=.2, calibration_fraction=.5):
    if not 0 < selection_fraction < 1 or not 0 < calibration_fraction < 1:
        raise ValueError("Partition fractions must be strictly between zero and one.")
    for table in (base_folds, siim_folds):
        if table.split_group_id.duplicated().any() or table[["split_group_id", "fold"]].isna().any().any():
            raise ValueError("Fold identities must be unique and complete.")
    if set(base.split_group_id) != set(base_folds.split_group_id):
        raise ValueError("Base groups do not exactly match original fold assignments.")
    rows = base.merge(base_folds, on="split_group_id", validate="many_to_one")
    groups = rows.groupby("split_group_id").agg(source=("source", "first"), target=("target", "max"), original_fold=("fold", "first")).reset_index()
    if set(groups.original_fold) != {0, 1, 2, 3, 4}:
        raise ValueError("Expected the unchanged five original base folds.")
    training, validation = groups[groups.original_fold.isin([2, 3, 4])], groups[groups.original_fold.eq(1)]
    _, select = train_test_split(training, test_size=selection_fraction, random_state=seed,
        stratify=training.source + "::" + training.target.astype(str))
    calibration, scored = train_test_split(validation, test_size=1-calibration_fraction, random_state=seed,
        stratify=validation.source + "::" + validation.target.astype(str))
    groups["study_role"] = "fit"
    groups.loc[groups.original_fold.eq(0), "study_role"] = "protected_test"
    groups.loc[groups.split_group_id.isin(select.split_group_id), "study_role"] = "model_selection"
    groups.loc[groups.split_group_id.isin(calibration.split_group_id), "study_role"] = "calibration"
    groups.loc[groups.split_group_id.isin(scored.split_group_id), "study_role"] = "scored"
    extra = siim.groupby("split_group_id").agg(source=("source", "first"), target=("target", "max")).reset_index()
    extra = extra.merge(siim_folds, on="split_group_id", how="left", validate="one_to_one").rename(columns={"fold": "original_fold"})
    if extra.original_fold.isna().any() or not extra.original_fold.isin([2, 3, 4]).all():
        raise ValueError("SIIM must retain existing training-only folds 2/3/4.")
    extra["study_role"] = "fit"
    partitions = pd.concat([groups, extra], ignore_index=True)
    if partitions.split_group_id.duplicated().any():
        raise ValueError("Base/SIIM split groups collide.")
    partitions["fold"] = partitions.original_fold.astype("int32")
    partitions.loc[partitions.study_role.eq("model_selection"), "fold"] = 5
    return partitions.sort_values("split_group_id").reset_index(drop=True)


def build_study_frames(base, siim, partitions):
    validate_frame(base, "corrected base")
    combined = pd.concat([base, siim], ignore_index=True, sort=False)
    validate_frame(combined, "augmented cohort")
    # Image IDs have a common ISIC namespace; do not hide a cross-source collision.
    if combined.image_id.duplicated().any():
        raise ValueError("Cross-source image IDs overlap.")
    roles = partitions[["split_group_id", "original_fold", "study_role"]]
    combined = combined.merge(roles, on="split_group_id", how="left", validate="many_to_one")
    if combined.study_role.isna().any():
        raise ValueError("Study partitions do not cover every row.")
    for column in ("lesion_id", "sha256", "split_group_id"):
        if combined.groupby(column).study_role.nunique().max() > 1:
            raise ValueError(f"{column} crosses study roles.")
    known = combined[combined.patient_id.notna()].copy()
    known["qualified_patient"] = known.source.astype(str) + "::" + known.patient_id.astype(str)
    if known.groupby("qualified_patient").study_role.nunique().max() > 1:
        raise ValueError("A known source-qualified patient crosses study roles.")
    is_base = combined.source.ne(SOURCE)
    training_roles = combined.study_role.isin(["fit", "model_selection", "protected_test"])
    result = {
        "base_manifest": combined[is_base].copy(), "augmented_manifest": combined.copy(),
        "base_training_manifest": combined[is_base & training_roles].copy(),
        "augmented_training_manifest": combined[training_roles].copy(),
        "calibration_manifest": combined[combined.study_role.eq("calibration")].copy(),
        "scored_manifest": combined[combined.study_role.eq("scored")].copy(),
        "model_selection_manifest": combined[combined.study_role.eq("model_selection")].copy(),
    }
    for name in ("base_training_manifest", "augmented_training_manifest"):
        if result[name].original_fold.eq(1).any():
            raise ValueError("Original validation entered a trainer manifest.")
    return result


def summarize(frame):
    result = []
    for keys, rows in frame.groupby(["study_role", "source"], sort=True):
        lesions = rows.drop_duplicates("lesion_id")
        result.append({"study_role": keys[0], "source": keys[1], "images": len(rows),
            "manifest_lesion_ids": len(lesions), "melanoma_images": int(rows.target.sum()),
            "melanoma_ids": int(lesions.target.sum()), "split_groups": int(rows.split_group_id.nunique()),
            "known_patients": int(rows.patient_id.nunique()),
            "known_melanoma_patients": int(rows.loc[rows.target.eq(1), "patient_id"].nunique()),
            "masked_diagnosis_images": int(rows.diagnosis_label_available.eq(0).sum())})
    return result


def verify_image_row(row):
    """Read actual bytes once and reject modified files or metadata mismatches."""
    path = runtime_path(row["image_path"])
    before = path.stat()
    actual = file_hash(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Image changed while reading: {row['image_id']}")
    if actual != row["sha256"] or after.st_size != int(row["file_size"]):
        raise ValueError(f"Actual image bytes differ from frozen metadata: {row['image_id']}")
    return {name: row[name] for name in (*IDENTITY, "image_path", "study_role")} | {
        "actual_sha256": actual, "verified_bytes": after.st_size, "verified_mtime_ns": after.st_mtime_ns}


def verify_images(frame, output, workers=2):
    if workers < 1 or workers > 2:
        raise ValueError("Integrity pass uses one or two workers.")
    if not frame.study_role.isin(["fit", "model_selection"]).all():
        raise ValueError("Integrity preparation must not open calibration/scored/protected-test images.")
    frame = frame.sort_values(["source", "image_id"]).reset_index(drop=True)
    completed, started, byte_count = [], time.monotonic(), 0
    progress = {"status": "verifying", "total_images": len(frame), "total_expected_bytes": int(frame.file_size.sum()),
                "images_verified": 0, "bytes_verified": 0, "workers": workers,
                "opened_original_validation_or_test_images": False}
    save_json(progress, output / "integrity_progress.json")
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(frame), 128):
                batch = list(executor.map(verify_image_row, frame.iloc[start:start+128].to_dict("records")))
                completed.extend(batch)
                byte_count += sum(row["verified_bytes"] for row in batch)
                progress.update(images_verified=len(completed), bytes_verified=byte_count,
                    elapsed_seconds=round(time.monotonic()-started, 3), updated_at=now())
                save_json(progress, output / "integrity_progress.json")
                print(f"Integrity {len(completed)}/{len(frame)} images; {byte_count / 1e9:.2f} GB; {time.monotonic()-started:.1f}s", flush=True)
    except Exception as error:
        progress.update(status="failed", error=str(error), updated_at=now())
        save_json(progress, output / "integrity_progress.json")
        raise
    inventory = pd.DataFrame(completed)
    save_csv(inventory, output / "verified_image_inventory.csv")
    progress.update(status="complete", inventory_sha256=file_hash(output / "verified_image_inventory.csv"), completed_at=now())
    save_json(progress, output / "integrity_progress.json")
    return progress


def prepare_data(output=DEFAULT_OUTPUT, seed=20261104, selection_fraction=.2,
                 calibration_fraction=.5, hash_workers=2, inputs=None):
    inputs = INPUTS if inputs is None else inputs
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    input_hashes = {name: {"path": str(path), "sha256": file_hash(path)} for name, path in inputs.items()}
    plan = {"version": 1, "seed": seed, "selection_fraction": selection_fraction,
        "calibration_fraction": calibration_fraction, "inputs": input_hashes,
        "code_sha256": {name: file_hash(ROOT / name) for name in CODE},
        "runtime": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "group_strata": "source + any-melanoma target; sorted group IDs; one deterministic stratified split, no seed search",
        "selection": "20% of original training groups; remaining 80% fit; all SIIM fit-only",
        "development": "Original validation groups split 50:50 calibration/scored; neither enters trainer manifests",
        "protected_test": "Original fold0 remains metadata-only; automatic finalization forbidden",
        "image_verification": "Actual SHA256 and size for every fit/model-selection image; no originalval/test image reads",
        "clinical_independence_claim": False}
    plan_path = output / "preparation_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Preparation inputs/code/runtime/partition changed; use a new output directory.")
    marker_path = output / "data_complete.json"
    if marker_path.exists():
        marker = json.loads(marker_path.read_text())
        for name, expected in marker["outputs_sha256"].items():
            if file_hash(output / name) != expected:
                raise ValueError("Completed prepared artifact changed.")
        return marker
    save_json(plan, plan_path)
    snapshot = output / "code_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name in CODE:
        source = (ROOT / name).read_bytes()
        destination = snapshot / name
        if destination.exists() and destination.read_bytes() != source:
            raise ValueError("Existing preparation source snapshot differs.")
        if not destination.exists():
            destination.write_bytes(source)
    base = pd.read_csv(inputs["base"], low_memory=False)
    if not base.target.eq(base.melanoma_label).all():
        raise ValueError("Corrected base binary labels disagree.")
    retained = pd.read_csv(inputs["retained"], low_memory=False)
    official = pd.read_csv(inputs["official"], low_memory=False)
    siim = clean_siim_rows(retained, official)
    cache = pd.read_csv(inputs["siim_cache"], low_memory=False)
    if cache.image_id.duplicated().any() or set(cache.image_id) != set(official.image_name):
        raise ValueError("SIIM integrity inventory does not match original metadata.")
    cache_check = siim[list(IDENTITY)].merge(cache[list(IDENTITY)], on=["source", "image_id"], validate="one_to_one", suffixes=("", "_cache"))
    if len(cache_check) != len(siim) or any(not cache_check[name].equals(cache_check[name+"_cache"]) for name in ("lesion_id", "split_group_id", "sha256")):
        raise ValueError("Retained SIIM identities/hashes differ from original integrity cache.")
    omitted = cache[~cache.image_id.isin(siim.image_id)].copy()
    if not omitted.sha256.isin(siim.sha256).all():
        raise ValueError("An omitted SIIM image is not explained by exact deduplication.")
    duplicate_groups = cache[cache.sha256.duplicated(False)].groupby("sha256")
    if duplicate_groups.target.nunique().max() > 1 or duplicate_groups.patient_id.nunique().max() > 1:
        raise ValueError("SIIM exact duplicates have conflicting binary labels/patient identity.")
    pairs = pd.read_csv(inputs["official_duplicates"])
    lookup = cache.set_index("image_id")
    for left, right in pairs[["image_name_1", "image_name_2"]].itertuples(index=False, name=None):
        if lookup.loc[left, "sha256"] != lookup.loc[right, "sha256"]:
            raise ValueError("An official duplicate pair lacks matching cached byte hashes.")
    base_folds = pd.read_csv(inputs["base_folds"])
    siim_folds = pd.read_csv(inputs["siim_folds"])
    partitions = partition_groups(base, base_folds, siim, siim_folds, seed, selection_fraction, calibration_fraction)
    frames = build_study_frames(base, siim, partitions)
    for name, frame in frames.items():
        save_csv(frame, output / f"{name}.csv")
    save_csv(partitions, output / "partitions.csv")
    save_csv(partitions[["split_group_id", "fold"]], output / "study_folds.csv")
    omitted["exclusion_reason"] = "Existing byte-identical SIIM duplicate; a retained row has the same cached SHA256"
    save_csv(omitted, output / "existing_duplicate_exclusions.csv")
    raw_patient_overlap = set(base.patient_id.dropna().astype(str)) & set(official.patient_id.astype(str))
    audit = {"created_at": now(), "input_sha256": input_hashes, "partition_counts": summarize(frames["augmented_manifest"]),
        "base_images": len(base), "eligible_siim_images": len(siim), "siim_melanoma_images": int(siim.target.sum()),
        "siim_known_patients": int(siim.patient_id.nunique()), "siim_known_positive_patients": int(siim.loc[siim.target.eq(1), "patient_id"].nunique()),
        "siim_official_input_images": len(official), "existing_exact_duplicate_exclusions": len(omitted),
        "official_duplicate_pairs": len(pairs), "cached_exact_duplicate_groups": len(duplicate_groups),
        "image_id_overlap_entire_base": len(set(base.image_id) & set(siim.image_id)),
        "sha256_overlap_entire_base": len(set(base.sha256) & set(siim.sha256)),
        "raw_available_patient_id_string_overlap": sorted(raw_patient_overlap),
        "source_lesion_id_string_overlap": sorted(set(base.source_lesion_id.dropna().astype(str)) & set(official.lesion_id.astype(str))),
        "identity_limit": "Patient ID strings are source-specific; no global patient linkage for HAM/BCN. DERM lesion IDs are image proxies. Zero ID/hash overlap does not prove independent people or rule out transformed duplicates.",
        "diagnosis_provenance": "SIIM binary target/diagnosis checked against original CSV. UNKNOWN keeps binary supervision and zero diagnosis supervision. Original generated histopathology strings preserved in diagnosis_method_original, not represented as independent confirmation.",
        "siim_label_distribution": siim.groupby(["diagnosis", "target", "diagnosis_label_available"]).size().rename("images").reset_index().to_dict("records"),
        "siim_resolution_distribution": siim.groupby(["width", "height"]).agg(images=("image_id", "size"), melanomas=("target", "sum")).reset_index().to_dict("records"),
        "source_diagnosis_distribution": frames["augmented_manifest"].groupby(["study_role", "source", "diagnosis", "target"]).size().rename("images").reset_index().to_dict("records"),
        "source_resolution_distribution": frames["augmented_manifest"].groupby(["source", "width", "height"]).agg(images=("image_id", "size"), melanomas=("target", "sum")).reset_index().to_dict("records"),
        "missing_siim_metadata": {name: int(siim[name].isna().sum()) for name in ("patient_id", "source_lesion_id", "age_approx", "sex", "anatom_site_general", "capture_date")},
        "source_originals_modified": False, "scored_predictions_used_for_partition": False,
        "opened_original_validation_or_test_images": False}
    save_json(audit, output / "data_audit.json")
    required_images = frames["augmented_manifest"].loc[lambda f: f.study_role.isin(["fit", "model_selection"])]
    integrity = verify_images(required_images, output, hash_workers)
    for name, binding in input_hashes.items():
        if file_hash(inputs[name]) != binding["sha256"]:
            raise ValueError("An original input changed during preparation.")
    for name, expected in plan["code_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError("Preparation code changed during integrity verification.")
    names = ["preparation_plan.json", "data_audit.json", "partitions.csv", "study_folds.csv", "existing_duplicate_exclusions.csv",
             "verified_image_inventory.csv", "integrity_progress.json", *[f"{name}.csv" for name in frames],
             *[f"code_snapshot/{name}" for name in CODE]]
    marker = {"completed_at": now(), "status": "complete", "image_verification": integrity,
        "outputs_sha256": {name: file_hash(output / name) for name in names},
        "clinical_independence_claim": False, "source_originals_modified": False}
    save_json(marker, marker_path)
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--hash-workers", type=int, default=2)
    args = parser.parse_args()
    marker = prepare_data(args.output, args.seed, hash_workers=args.hash_workers)
    print(json.dumps({"output": str(args.output), "status": marker["status"]}, indent=2))


if __name__ == "__main__":
    main()
