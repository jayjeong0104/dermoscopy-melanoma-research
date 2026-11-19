"""Candidate border-trim inference; unchanged SIIM role/hash/aggregation guards."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

import bcn_border_preprocessing as border

from artifact_io import save_csv
from compare_model_runs import file_hash
from foundation_common import fingerprint, read_chunk, runtime_path, save_chunk, save_json

ROOT = Path(__file__).resolve().parent
ORIGINAL_VALIDATION = ROOT / "artifacts/natural_lesion_20261006/training/run_20261006_174318/val_split.csv"
ORIGINAL_VALIDATION_SHA256 = "531b952616adeb8aa2187a5e5d22ace7cf726df0e7b687968029653ac5f63483"
DIAGNOSES = ("AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC")
FEATURE_NAMES = ("age_scaled", "age_missing", "sex_female", "sex_male", "sex_unknown",
    "site_head_neck", "site_torso", "site_upper_extremity", "site_lower_extremity", "site_acral", "site_genital", "site_unknown")
IDENTITY = ["source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis", "diagnosis_label_available", "sha256", "image_path"]
CODE = ("evaluate_bcn_border_gpu.py", "bcn_border_preprocessing.py", "train_bcn_border.py",
    "evaluate_siim_diversity_gpu.py", "train_multitask.py", "foundation_common.py",
    "artifact_io.py", "compare_model_runs.py", "run_clean_panderm_review.py")
CHUNK_IMAGES = 256


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_study_manifest(manifest, original_validation=ORIGINAL_VALIDATION,
        expected_validation_sha=ORIGINAL_VALIDATION_SHA256):
    """Check roles and bound original validation membership before opening any image."""
    manifest = Path(manifest)
    frame = pd.read_csv(manifest, low_memory=False)
    required = IDENTITY + ["study_role", "original_fold"]
    if not set(required).issubset(frame) or frame[required].isna().any().any() or frame.empty:
        raise ValueError("Study manifest has incomplete identities or roles.")
    roles = set(frame.study_role)
    if len(roles) != 1 or not roles <= {"calibration", "scored"}:
        raise ValueError("Only a single calibration or scored role is permitted; protected/test/fit access is forbidden.")
    if not frame.original_fold.eq(1).all() or ("fold" in frame and not frame.fold.eq(1).all()):
        raise ValueError("Inference requires original validation fold 1; fold0/test access is forbidden.")
    if frame.duplicated(["source", "image_id"]).any() or frame.sha256.duplicated().any():
        raise ValueError("Duplicate study image identities or byte hashes.")
    if not frame.sha256.astype(str).str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError("Invalid study image SHA256.")
    if not frame.target.isin([0, 1]).all() or not frame.target.eq(frame.diagnosis.eq("MEL").astype(int)).all():
        raise ValueError("Study melanoma targets disagree with diagnoses.")
    if not frame.diagnosis.isin((*DIAGNOSES, "UNKNOWN")).all() or not frame.diagnosis_label_available.eq(frame.diagnosis.ne("UNKNOWN").astype(int)).all():
        raise ValueError("Unsupported diagnosis or supervision mask.")
    if frame.groupby("lesion_id")[["source", "split_group_id", "target", "diagnosis", "diagnosis_label_available"]].nunique().ne(1).any().any():
        raise ValueError("Conflicting lesion source, group, or labels.")
    marker_path = manifest.parent / "data_complete.json"
    marker = read_json(marker_path)
    if marker.get("status") != "complete" or marker.get("outputs_sha256", {}).get(manifest.name) != file_hash(manifest):
        raise ValueError("Manifest is not bound to completed study preparation.")
    if file_hash(Path(original_validation)) != expected_validation_sha:
        raise ValueError("Original validation split byte hash changed.")
    original = pd.read_csv(original_validation, usecols=IDENTITY)
    if original.duplicated(["source", "image_id"]).any():
        raise ValueError("Original validation image IDs are duplicated.")
    merged = frame[IDENTITY].merge(original, on=IDENTITY, how="left", indicator=True, validate="one_to_one")
    if not merged._merge.eq("both").all():
        raise ValueError("Study rows differ from bound original validation identities/labels/paths/hashes.")
    # Every image of a selected lesion and group must retain the same study role.
    group_rows = original[original.split_group_id.isin(frame.split_group_id)]
    if set(zip(group_rows.source, group_rows.image_id)) != set(zip(frame.source, frame.image_id)):
        raise ValueError("Study role omits images from a selected validation group.")
    return frame.sort_values(["source", "image_id"]).reset_index(drop=True)


def unknown_metadata_encoder(schema, encoder_type):
    """Use the saved/shared training median, not a refitted or zero metadata vector."""
    median = float(schema["age_median"])
    if not np.isfinite(median) or not 0 <= median <= 100 or tuple(schema["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Unsupported metadata schema or age median.")
    return encoder_type(age_median=median, feature_names=FEATURE_NAMES)


def verify_image_bytes(rows):
    for row in rows.itertuples():
        if file_hash(runtime_path(str(row.image_path))) != row.sha256:
            raise ValueError(f"Image byte hash changed: {row.source}/{row.image_id}")


def chunk_key(plan, start, rows):
    return fingerprint({"plan": plan, "start": start, "identities": rows[IDENTITY].to_dict("records")})


def validate_probabilities(values, rows):
    values = np.asarray(values)
    if values.shape != (rows, 9) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid direct/diagnosis prediction dimensions or probabilities.")
    if not np.allclose(values[:, 1:].sum(axis=1), 1., atol=1e-5):
        raise ValueError("Diagnosis probabilities do not sum to one.")
    return values.astype("float32")


def prepare_training_frame(frame):
    prepared = frame.copy()
    prepared["runtime_image_path"] = prepared.image_path.map(lambda value: str(runtime_path(str(value))))
    prepared["diagnosis_index"] = prepared.diagnosis.map({name: index for index, name in enumerate(DIAGNOSES)}).fillna(0).astype("int32")
    prepared["target_name"] = np.where(prepared.target.eq(1), "melanoma", "not_melanoma")
    prepared["age_approx"], prepared["sex"], prepared["anatom_site_general"] = pd.NA, "unknown", "unknown"
    return prepared


def lesion_predictions(frame, values, aggregate):
    """Call the trainer's canonical aggregation and join groups without positional guessing."""
    values = validate_probabilities(values, len(frame))
    lesions, diagnosis = aggregate(prepare_training_frame(frame), values[:, 0], values[:, 1:])
    if diagnosis is None or diagnosis.shape != (len(lesions), len(DIAGNOSES)):
        raise ValueError("Missing aggregated diagnosis predictions.")
    for index, name in enumerate(DIAGNOSES):
        lesions[f"diagnosis_probability_{name}"] = diagnosis[:, index]
    groups = frame.groupby(["source", "lesion_id", "target"], sort=True).split_group_id.first().reset_index()
    lesions = lesions.merge(groups, on=["source", "lesion_id", "target"], how="outer", indicator=True, validate="one_to_one")
    if not lesions._merge.eq("both").all() or len(lesions) != len(groups):
        raise ValueError("Aggregated lesion identities do not align with study groups.")
    lesions = lesions.rename(columns={"probability": "direct_probability"}).drop(columns="_merge")
    lesions["study_role"] = frame.study_role.iloc[0]
    return lesions.sort_values(["source", "lesion_id"]).reset_index(drop=True)


def verify_completed(output, plan):
    marker = read_json(output / "inference_complete.json")
    required = {"inference_plan.json", "predictions.csv", "image_predictions.csv",
        *[f"images_{start:06d}.npz" for start in range(0, plan["images"], plan["chunk_images"])],
        *[f"code_snapshot/{name}" for name in plan["code_sha256"]]}
    bindings = marker.get("outputs_sha256", {})
    if marker.get("plan_fingerprint") != fingerprint(plan) or not required.issubset(bindings):
        raise ValueError("Inference completion is not bound to this plan and required outputs.")
    for name, expected in bindings.items():
        path = output / name
        if not path.resolve().is_relative_to(output.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Completed inference output changed: {name}")
    return marker


def infer(model_path, run_dir, manifest, output, seed=42, expected_model_sha256=None):
    model_path, run_dir, manifest, output = map(Path, (model_path, run_dir, manifest, output))
    if model_path.resolve().parent != run_dir.resolve():
        raise ValueError("Checkpoint must be inside the selected run directory.")
    frame = load_study_manifest(manifest)  # Fails before TF import or image reads.
    model_sha = file_hash(model_path)
    if expected_model_sha256 is not None and model_sha != expected_model_sha256:
        raise ValueError("Selected checkpoint SHA256 differs from the requested model.")
    config = read_json(run_dir / "run_config.json")
    if config.get("binary_target") != "melanoma" or config.get("image_size") != 300 or tuple(config.get("diagnoses", ())) != DIAGNOSES:
        raise ValueError("Unsupported checkpoint target, resolution, or diagnosis order.")
    if config.get("mixed_precision_policy") != "mixed_float16" or config.get("training_metadata_policy") != "unknown":
        raise ValueError("Expected the fixed mixed-float16, unknown-metadata study recipe.")
    border_recipe = border.require_recipe(config)
    schema = read_json(run_dir / "metadata_schema.json")
    import tensorflow as tf
    import train_multitask as training
    border.install(training)
    runtime = training.configure_runtime("on")
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("The inference worker requires a GPU.")
    training.set_random_seeds(seed)
    tf.config.experimental.enable_op_determinism()
    encoder = unknown_metadata_encoder(schema, training.MetadataEncoder)
    plan = {"version": 1, **border_recipe, "model_sha256": model_sha,
        "selection_checkpoint_sha256_verified": expected_model_sha256 is not None,
        "metadata_schema_sha256": file_hash(run_dir / "metadata_schema.json"),
        "run_config_sha256": file_hash(run_dir / "run_config.json"), "manifest_sha256": file_hash(manifest),
        "preparation_complete_sha256": file_hash(manifest.parent / "data_complete.json"),
        "original_validation_sha256": ORIGINAL_VALIDATION_SHA256,
        "input_identity_sha256": fingerprint(frame[IDENTITY].to_dict("records")), "study_role": frame.study_role.iloc[0],
        "images": len(frame), "seed": seed, "batch_size": 4, "image_size": 300, "views": 1,
        "tta_scheme": "d4_v2", "metadata": "unknown using saved median", "chunk_images": CHUNK_IMAGES,
        "direct_aggregation": "sigmoid_mean_clipped_logit", "clip": 1e-6,
        "diagnosis_aggregation": "arithmetic_mean", "tensorflow_version": tf.__version__, "keras_version": tf.keras.__version__,
        "mixed_precision_policy": runtime["mixed_precision_policy"], "op_determinism": True,
        "code_sha256": {name: file_hash(ROOT / name) for name in CODE}, "test_or_hiba_inference": False}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "inference_plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Inference cache inputs, runtime, or code changed; use a fresh output.")
    if (output / "inference_complete.json").exists():
        return verify_completed(output, plan)
    save_json(plan_path, plan)
    snapshot = output / "code_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name, expected in plan["code_sha256"].items():
        saved = snapshot / name
        if saved.exists() and file_hash(saved) != expected:
            raise ValueError(f"Inference source snapshot changed: {name}")
        if not saved.exists():
            shutil.copyfile(ROOT / name, saved)
    model = tf.keras.models.load_model(model_path, compile=False)
    parts, chunk_names = [], []
    for start in range(0, len(frame), CHUNK_IMAGES):
        rows = frame.iloc[start:start + CHUNK_IMAGES]
        path = output / f"images_{start:06d}.npz"
        key = chunk_key(plan, start, rows)
        verify_image_bytes(rows)  # Every eligible file is verified before decoding or cache reuse.
        if path.exists():
            values = read_chunk(path, key, len(rows), 9)
        else:
            dataset = training.build_dataset(prepare_training_frame(rows), encoder, image_size=300,
                batch_size=4, training=False, data_workers=2, seed=seed, prefetch_batches=1, mask_metadata=True)
            direct, diagnosis = training.unpack_predictions(model, model.predict(dataset, verbose=0))
            values = validate_probabilities(np.column_stack((direct, diagnosis)), len(rows))
            verify_image_bytes(rows)
            save_chunk(path, values, key)
        parts.append(validate_probabilities(values, len(rows)))
        chunk_names.append(path.name)
        save_json(output / "status.json", {"status": "running", "images_done": start + len(rows),
            "images_total": len(frame), "updated_at": now()})
        print(f"{plan['study_role']}: {start + len(rows)}/{len(frame)}", flush=True)
    values = np.concatenate(parts)
    lesions = lesion_predictions(frame, values, training.aggregate_predictions_by_lesion)
    save_csv(lesions, output / "predictions.csv")
    images = frame[IDENTITY + ["study_role"]].copy()
    images["direct_probability"] = values[:, 0]
    for index, name in enumerate(DIAGNOSES):
        images[f"diagnosis_probability_{name}"] = values[:, index + 1]
    save_csv(images, output / "image_predictions.csv")
    for path, expected in ((model_path, model_sha), (manifest, plan["manifest_sha256"]),
            (manifest.parent / "data_complete.json", plan["preparation_complete_sha256"]),
            (ORIGINAL_VALIDATION, ORIGINAL_VALIDATION_SHA256),
            (run_dir / "metadata_schema.json", plan["metadata_schema_sha256"]),
            (run_dir / "run_config.json", plan["run_config_sha256"])):
        if file_hash(path) != expected:
            raise ValueError(f"Inference input changed during execution: {path.name}")
    if any(file_hash(ROOT / name) != expected for name, expected in plan["code_sha256"].items()):
        raise ValueError("Inference source changed during execution.")
    names = ["inference_plan.json", "predictions.csv", "image_predictions.csv", *chunk_names,
        *[f"code_snapshot/{name}" for name in CODE]]
    marker = {"completed_at": now(), "plan_fingerprint": fingerprint(plan), "images": len(frame),
        "lesions": len(lesions), "study_role": plan["study_role"], "test_or_hiba_inference": False,
        "outputs_sha256": {name: file_hash(output / name) for name in names}}
    save_json(output / "inference_complete.json", marker)
    save_json(output / "status.json", {"status": "complete", "updated_at": now()})
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "run-dir", "manifest", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 137, 314), default=42)
    parser.add_argument("--expected-model-sha256")
    args = parser.parse_args()
    from run_clean_panderm_review import execution_lock
    with execution_lock(args.output):
        marker = infer(args.model, args.run_dir, args.manifest, args.output, args.seed, args.expected_model_sha256)
    print(json.dumps({"status": "complete", "images": marker["images"], "lesions": marker["lesions"]}))


if __name__ == "__main__":
    main()
