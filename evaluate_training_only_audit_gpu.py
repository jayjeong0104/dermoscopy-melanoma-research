"""One-view inference restricted to nested held-out groups of the frozen fitting pool."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from artifact_io import save_csv
from compare_model_runs import file_hash
from foundation_common import fingerprint, read_chunk, runtime_path, save_chunk, save_json

ROOT = Path(__file__).resolve().parent
AUDIT_ROOT = ROOT / 'artifacts/training_error_study_20261104/audit'
ORIGINAL_FIT = AUDIT_ROOT / 'fit_manifest.csv'
ORIGINAL_FIT_SHA256 = None
DIAGNOSES = ("AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC")
FEATURE_NAMES = ("age_scaled", "age_missing", "sex_female", "sex_male", "sex_unknown",
    "site_head_neck", "site_torso", "site_upper_extremity", "site_lower_extremity", "site_acral", "site_genital", "site_unknown")
IDENTITY = ["source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis", "diagnosis_label_available", "sha256", "image_path"]
CODE = ("evaluate_training_only_audit_gpu.py", "run_training_only_audit.py", "train_multitask.py", "foundation_common.py",
    "artifact_io.py", "compare_model_runs.py", "run_clean_panderm_review.py")
CHUNK_IMAGES = 256


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_study_manifest(manifest):
    from run_siim_diversity_study import check_frozen
    manifest = Path(manifest)
    plan = read_json(AUDIT_ROOT / 'audit_plan.json')
    check_frozen(plan)
    if manifest.resolve().parent.parent != AUDIT_ROOT.resolve():
        raise ValueError('Audit manifest outside frozen fold directory.')
    if manifest.name not in {'selection_manifest.csv', 'oof_manifest.csv'}:
        raise ValueError('Only training-pool inner selection or OOF inference permitted.')
    frame = pd.read_csv(manifest, low_memory=False)
    required = IDENTITY + ['study_role', 'original_fold', 'audit_role']
    if frame.empty or not set(required).issubset(frame) or frame[required].isna().any().any():
        raise ValueError('Incomplete audit metadata.')
    role = manifest.name.removesuffix('_manifest.csv')
    if not frame.study_role.eq('fit').all() or not frame.audit_role.eq(role).all() or not frame.original_fold.isin([2,3,4]).all():
        raise ValueError('Original selection/validation/test/protected rows cannot enter audit inference.')
    if file_hash(ORIGINAL_FIT) != ORIGINAL_FIT_SHA256:
        raise ValueError('Frozen audit fitting manifest changed.')
    original = pd.read_csv(ORIGINAL_FIT, low_memory=False)
    merged = frame[IDENTITY].merge(original[IDENTITY], on=IDENTITY, how='left', indicator=True, validate='one_to_one')
    if not merged._merge.eq('both').all():
        raise ValueError('Audit row differs from frozen fitting identity or label.')
    whole = original[original.split_group_id.isin(frame.split_group_id)]
    if set(zip(whole.source,whole.image_id)) != set(zip(frame.source,frame.image_id)):
        raise ValueError('Audit inference must include complete held-out groups.')
    train = pd.read_csv(manifest.parent/'train_manifest.csv',low_memory=False)
    selection = pd.read_csv(manifest.parent/'selection_manifest.csv',low_memory=False)
    oof = pd.read_csv(manifest.parent/'oof_manifest.csv',low_memory=False)
    for first,second in ((train,selection),(train,oof),(selection,oof)):
        for column in ('split_group_id','lesion_id','sha256','image_id'):
            if set(first[column]) & set(second[column]):
                raise ValueError('Audit fitting/selection/OOF identity overlap.')
    if not frame.target.isin([0,1]).all() or not frame.target.eq(frame.diagnosis.eq('MEL').astype(int)).all():
        raise ValueError('Invalid audit labels.')
    frame['study_role'] = 'audit_' + role
    return frame.sort_values(['source','image_id']).reset_index(drop=True)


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


def verify_model_partition(run_dir, manifest, model_path, expected_sha):
    from run_siim_diversity_study import verify_marker
    run_dir, manifest, model_path = map(Path, (run_dir, manifest, model_path))
    fold = manifest.parent
    if run_dir.resolve().parent != (fold/'training').resolve() or model_path.resolve().parent != run_dir.resolve():
        raise ValueError('Audit checkpoint must belong to this held-out fold training directory.')
    if expected_sha is None or file_hash(model_path) != expected_sha:
        raise ValueError('An explicit matching selected checkpoint hash is required.')
    complete = verify_marker(fold, 'training_complete.json')
    selected = read_json(fold/'selection.json')['selected']
    if Path(complete['run_dir']).resolve() != run_dir.resolve() or Path(selected['checkpoint']).resolve() != model_path.resolve() or selected['sha256'] != expected_sha:
        raise ValueError('Audit completion/selection is for a different model.')
    config=read_json(run_dir/'run_config.json')
    if config.get('weights') != 'imagenet' or config.get('warm_start_model') is not None or config.get('finalization_mode') != 'none':
        raise ValueError('Audit models must start from ImageNet with finalization disabled.')
    policy=fold/'sampling_policy.json'
    if config.get('sampling_policy_file_sha256') != file_hash(policy):
        raise ValueError('Audit run used a different fitting sampling policy.')
    hashes={}
    for actual_name, expected_name in (('train','train'),('val','selection'),('test','oof')):
        actual_path=run_dir/f'{actual_name}_split.csv'
        expected_path=fold/f'{expected_name}_manifest.csv'
        actual=pd.read_csv(actual_path,low_memory=False)[IDENTITY].sort_values(['source','image_id']).reset_index(drop=True)
        expected=pd.read_csv(expected_path,low_memory=False)[IDENTITY].sort_values(['source','image_id']).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False)
        except AssertionError as error:
            raise ValueError('Saved model fitting/selection/OOF identities differ from the frozen audit partition.') from error
        hashes[str(actual_path.relative_to(AUDIT_ROOT))]=file_hash(actual_path)
        hashes[str(expected_path.relative_to(AUDIT_ROOT))]=file_hash(expected_path)
    hashes[str((fold/'training_complete.json').relative_to(AUDIT_ROOT))]=file_hash(fold/'training_complete.json')
    hashes[str((fold/'selection.json').relative_to(AUDIT_ROOT))]=file_hash(fold/'selection.json')
    return hashes


def infer(model_path, run_dir, manifest, output, seed=42, expected_model_sha256=None):
    model_path, run_dir, manifest, output = map(Path, (model_path, run_dir, manifest, output))
    if model_path.resolve().parent != run_dir.resolve():
        raise ValueError("Checkpoint must be inside the selected run directory.")
    frame = load_study_manifest(manifest)  # Fails before TF import or image reads.
    partition_bindings = verify_model_partition(run_dir, manifest, model_path, expected_model_sha256)
    model_sha = file_hash(model_path)
    if expected_model_sha256 is not None and model_sha != expected_model_sha256:
        raise ValueError("Selected checkpoint SHA256 differs from the requested model.")
    config = read_json(run_dir / "run_config.json")
    if config.get("binary_target") != "melanoma" or config.get("image_size") != 300 or tuple(config.get("diagnoses", ())) != DIAGNOSES:
        raise ValueError("Unsupported checkpoint target, resolution, or diagnosis order.")
    if config.get("mixed_precision_policy") != "mixed_float16" or config.get("training_metadata_policy") != "unknown":
        raise ValueError("Expected the fixed mixed-float16, unknown-metadata study recipe.")
    schema = read_json(run_dir / "metadata_schema.json")
    import tensorflow as tf
    import train_multitask as training
    runtime = training.configure_runtime("on")
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("The inference worker requires a GPU.")
    training.set_random_seeds(seed)
    tf.config.experimental.enable_op_determinism()
    encoder = unknown_metadata_encoder(schema, training.MetadataEncoder)
    plan = {"version": 1, "model_sha256": model_sha,
        "model_partition_sha256": partition_bindings,
        "selection_checkpoint_sha256_verified": expected_model_sha256 is not None,
        "metadata_schema_sha256": file_hash(run_dir / "metadata_schema.json"),
        "run_config_sha256": file_hash(run_dir / "run_config.json"), "manifest_sha256": file_hash(manifest),
        "preparation_complete_sha256": file_hash(AUDIT_ROOT / "audit_plan.json"),
        "original_fit_sha256": ORIGINAL_FIT_SHA256,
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
            (AUDIT_ROOT / "audit_plan.json", plan["preparation_complete_sha256"]),
            (ORIGINAL_FIT, ORIGINAL_FIT_SHA256),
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
    parser.add_argument("--seed", type=int, choices=(42,43), default=42)
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--audit-root", required=True, type=Path)
    args = parser.parse_args()
    global AUDIT_ROOT, ORIGINAL_FIT, ORIGINAL_FIT_SHA256
    AUDIT_ROOT = args.audit_root.resolve()
    ORIGINAL_FIT = AUDIT_ROOT / "fit_manifest.csv"
    ORIGINAL_FIT_SHA256 = read_json(AUDIT_ROOT / "audit_plan.json")["input_sha256"][str(ORIGINAL_FIT.relative_to(ROOT))]
    from run_clean_panderm_review import execution_lock
    with execution_lock(args.output):
        marker = infer(args.model, args.run_dir, args.manifest, args.output, args.seed, args.expected_model_sha256)
    print(json.dumps({"status": "complete", "images": marker["images"], "lesions": marker["lesions"]}))


if __name__ == "__main__":
    main()
