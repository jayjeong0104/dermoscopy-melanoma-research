"""Preregistered, fitting/inner-selection-only inference and exposure audit.

The checkpoint, manifests and threshold are fixed. No training, threshold search,
outer validation, test or external cohort access is supported by this worker.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from artifact_io import save_csv
from controlled_sampling import load_policy
from foundation_common import fingerprint, read_chunk, runtime_path, save_chunk, save_json
from evaluate_siim_diversity_gpu import (IDENTITY, DIAGNOSES, unknown_metadata_encoder,
    verify_image_bytes, prepare_training_frame, validate_probabilities, lesion_predictions)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts/fit_regime_20261108"
ORIGIN = ROOT / "artifacts/training_error_study_20261104"
RUN = ORIGIN / "seed_42/control/training/run_20261104_171801"
MODEL = RUN / "best_finetune_model.keras"
MODEL_SHA = "4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f"
THRESHOLD = 0.1932803392410278
ROLES = {"fit": (RUN / "train_split.csv", 15491),
         "selection": (ORIGIN / "data/model_selection_manifest.csv", 3837)}
SOURCES = ("BCN20000", "DERM12345", "HAM10000")
CHUNK_IMAGES = 256
BATCH_SIZE = 4  # LesionValidation uses val_ds built with args.batch_size, not final-worker evaluation_batch_size.
TF_VERSION, KERAS_VERSION = "2.21.0", "3.15.1"
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 20261108
BOUND = {
    ROOT / "train_multitask.py": "709bdf3eee0a49bcc53e817f701de997f5c47d6e98f9df2249e55f0a0c52287d",
    RUN / "train_split.csv": "6d6cdfe9fcb427be83f339a3a8f1ea67798cc9b4e323603dc5a40c1b6b9fd91d",
    RUN / "val_split.csv": "91b3a9a3c3b969ac5f77a02f26236557c0b87691587cbece05509befdc3bc5ae",
    ROLES["selection"][0]: "fa7f9b0669754785e8e7092ff0247bfe7818cbed468fa9576b9cd29d8fc7ff42",
    RUN / "run_config.json": "86accfefee5481075376bb8da27671afa549a7972a29733a4d3e0a8b2606c15a",
    RUN / "metadata_schema.json": "d7e480fe5bb5a9f8de186acfacab43588eee0e9682979685da54be8e8de7f5de",
    RUN / "training_history.csv": "fdb3ca2533101cacb6ee9e8ef3a4d3474d778fcaf4857d8f9a58dd9d1623d826",
    RUN / "sampling_budget_head.json": "e6a42dbb94ea5bb4dc1f3858aa34940d2be6d5b5233a37ea5af5465fbc95a57e",
    RUN / "sampling_budget_finetune.json": "644dc5e0decd9f1581e780219c7dee83a162f5de42654e31606d2c239bec968c",
    RUN / "sampling_exposure_consumed.json": "de3359770ee9029ec2ce181edb968c861d3ee5646ad389cbd0806c82b8ca37f9",
    ORIGIN / "policies/control_42.json": "75f53c9ca62d967c67df494f52b1cd847146d2ae44f919c3eedcddd2d508ab4a",
    ORIGIN / "seed_42/control/selection.json": "86154e884c2bf72f324f43e00c5bfea902667ed6effbcc8673b9d360c39b394a",
    MODEL: MODEL_SHA,
}
CODE = ("fit_regime_audit.py", "test_fit_regime_audit.py", "train_multitask.py", "controlled_sampling.py",
        "evaluate_siim_diversity_gpu.py", "foundation_common.py", "artifact_io.py", "compare_model_runs.py", "run_clean_panderm_review.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, value):
    if Path(path).exists():
        raise FileExistsError(f"Preserve existing artifact: {path}")
    save_json(path, value)


def validate_frame(frame, role):
    if role not in ROLES:
        raise ValueError("Only fixed fit and inner selection roles are allowed")
    expected_role = "fit" if role == "fit" else "model_selection"
    if not set(IDENTITY + ["study_role", "original_fold"]).issubset(frame):
        raise ValueError("Incomplete role identities")
    if frame[IDENTITY].isna().any().any() or set(frame.study_role) != {expected_role}:
        raise ValueError("Wrong role or missing identity")
    if not set(frame.source).issubset(SOURCES) or not frame.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Outer/test/external source or fold forbidden")
    if frame.duplicated(["source", "image_id"]).any() or frame.sha256.duplicated().any():
        raise ValueError("Duplicate image IDs or byte hashes")
    if not frame.target.isin([0, 1]).all() or not frame.target.eq(frame.diagnosis.eq("MEL").astype(int)).all():
        raise ValueError("Explicit binary labels inconsistent")
    if (not frame.diagnosis.isin((*DIAGNOSES, "UNKNOWN")).all()
            or not frame.diagnosis_label_available.eq(frame.diagnosis.ne("UNKNOWN").astype(int)).all()):
        raise ValueError("Unexpected diagnosis supervision")
    if frame.groupby("lesion_id")[["source", "split_group_id", "target", "diagnosis"]].nunique().ne(1).any().any():
        raise ValueError("Lesion groups cross labels or identities")
    return frame.sort_values(["source", "image_id"]).reset_index(drop=True)


def reconstruct_exposure(frame, policy_path):
    policy, aligned = load_policy(policy_path, frame)
    if policy["stages"]["head"]["epochs"] != 2 or policy["stages"]["finetune"]["epochs"] != 4:
        raise ValueError("Unexpected original control budget")
    if any(s["steps_per_epoch"] != 1000 or s["batch_size"] != 4 for s in policy["stages"].values()):
        raise ValueError("Unexpected original stage draw geometry")
    # Head2 is the selected head restored before fine-tuning; selected FT3 saw
    # only the first12k fine-tuning draws, not the final fourth epoch.
    draws = np.r_[aligned["head"][:8000], aligned["finetune"][:12000]]
    counts = np.bincount(draws, minlength=len(frame))
    result = frame.copy()
    result["selected_checkpoint_image_draws"] = counts
    result["selected_checkpoint_lesion_draws"] = result.groupby("lesion_id").selected_checkpoint_image_draws.transform("sum")
    result["selected_checkpoint_group_draws"] = result.groupby("split_group_id").selected_checkpoint_image_draws.transform("sum")
    return result, policy


def original_inputs():
    for path, expected in BOUND.items():
        if sha(path) != expected:
            raise ValueError(f"Fixed input hash changed: {path.relative_to(ROOT)}")
    config = read_json(RUN / "run_config.json")
    if (config["batch_size"] != BATCH_SIZE or config["image_size"] != 300 or config["binary_target"] != "melanoma"
            or config["mixed_precision_policy"] != "mixed_float16" or config["training_metadata_policy"] != "unknown"):
        raise ValueError("Original inference recipe changed")
    selected = read_json(ORIGIN / "seed_42/control/selection.json")["selected"]
    if selected["sha256"] != MODEL_SHA or selected["stage"] != "finetune" or selected["epoch_one_based"] != 3:
        raise ValueError("Wrong selected checkpoint")
    hist = pd.read_csv(RUN / "training_history.csv")
    row = hist.loc[hist.stage.eq("finetune") & hist.epoch.eq(2)].iloc[0]
    if float(row.val_lesion_threshold) != THRESHOLD or float(row.val_lesion_direct_weight) != 1.0:
        raise ValueError("Selected operating policy changed")
    fit = validate_frame(pd.read_csv(ROLES["fit"][0], low_memory=False), "fit")
    selection = validate_frame(pd.read_csv(ROLES["selection"][0], low_memory=False), "selection")
    saved_val = validate_frame(pd.read_csv(RUN / "val_split.csv", low_memory=False), "selection")
    if not selection[IDENTITY].equals(saved_val[IDENTITY]):
        raise ValueError("Inner-selection identities differ from original run")
    for key in ("lesion_id", "split_group_id", "sha256"):
        if set(fit[key]) & set(selection[key]):
            raise ValueError(f"Fit/selection overlap: {key}")
    if len(fit) != 15491 or len(selection) != 3837:
        raise ValueError("Fixed cohort counts changed")
    return fit, selection


def prepare():
    if (OUTPUT / "preparation_complete.json").exists():
        return verify_preparation()
    fit, selection = original_inputs()
    fit, policy = reconstruct_exposure(fit, ORIGIN / "policies/control_42.json")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    names = ["fit_manifest.csv", "selection_manifest.csv", "image_exposure.csv", "exposure_summary.json", "audit_plan.json"]
    if any((OUTPUT / name).exists() for name in names):
        raise ValueError("Incomplete existing preparation; preserve and investigate")
    save_csv(fit, OUTPUT / "fit_manifest.csv")
    save_csv(selection, OUTPUT / "selection_manifest.csv")
    exposure_cols = ["source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis", "patient_id",
                     "selected_checkpoint_image_draws", "selected_checkpoint_lesion_draws", "selected_checkpoint_group_draws"]
    save_csv(fit[exposure_cols], OUTPUT / "image_exposure.csv")
    counts = {"draws": int(fit.selected_checkpoint_image_draws.sum()), "images": len(fit), "lesions": fit.lesion_id.nunique(), "groups": fit.split_group_id.nunique(),
              "drawn_images": int(fit.selected_checkpoint_image_draws.gt(0).sum()),
              "drawn_lesions": fit.loc[fit.selected_checkpoint_lesion_draws.gt(0)].lesion_id.nunique(),
              "drawn_groups": fit.loc[fit.selected_checkpoint_group_draws.gt(0)].split_group_id.nunique()}
    save_json(OUTPUT / "exposure_summary.json", {"counts": counts,
        "by_source_class": fit.groupby(["source", "target"]).apply(lambda g: pd.Series({"images": len(g), "drawn_images": int(g.selected_checkpoint_image_draws.gt(0).sum()), "lesions": g.lesion_id.nunique(), "drawn_lesions": g.loc[g.selected_checkpoint_lesion_draws.gt(0)].lesion_id.nunique(), "groups": g.split_group_id.nunique(), "drawn_groups": g.loc[g.selected_checkpoint_group_draws.gt(0)].split_group_id.nunique()}), include_groups=False).reset_index().to_dict("records"),
        "policy_content_sha256": policy["content_sha256"], "selected_epochs": {"head": 2, "finetune": 3},
        "caveat": "Drawn means scheduled/consumed exposure before selected checkpoint, not proof of an optimizer contribution; dynamic loss scaling skipped one nominal fine-tune update. Patient grouping uses known IDs and lesion fallback; unknown patients prevent independence certification."})
    snapshot = OUTPUT / "code_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name in CODE:
        shutil.copyfile(ROOT / name, snapshot / name)
    plan = {"version": 1, "created_at_utc": now(), "hypothesis": "Same-inference fit/inner-selection gaps may distinguish optimization difficulty from memorization/generalization loss; no result alone proves underfit, overfit, label error or source shortcut.",
        "model_sha256": MODEL_SHA, "fixed_threshold": THRESHOLD, "threshold_source": "Logged selected FTepoch3 inner-selection threshold; not refitted in this audit",
        "roles": {role: {"images": len(frame), "lesions": frame.lesion_id.nunique(), "groups": frame.split_group_id.nunique(), "manifest": f"{role}_manifest.csv"} for role, frame in [("fit", fit), ("selection", selection)]},
        "inference": {"image_size": 300, "batch_size": BATCH_SIZE, "views": 1, "augmentation": False, "dropout": False, "metadata": "unknown using saved training median", "mixed_precision": "mixed_float16", "aggregation": "sigmoid_mean_clipped_logit", "clip": 1e-6, "chunk_images": CHUNK_IMAGES},
        "analysis": {"units": ["image", "recorded_lesion"], "metrics": ["BCE", "Brier", "ROC_AUC", "average_precision", "class_balanced_BCE", "sensitivity", "specificity_at_fixed_logged_threshold"], "strata": ["source", "binary_class", "drawn_image", "drawn_lesion", "drawn_group"], "standardization": "Equal source mass; within each source equal positive/negative mass for BCE/Brier. Sensitivity/specificity macro-average sources. AP remains raw prevalence dependent.", "bootstrap_replicates": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap": "Independent source-stratified known-group resampling in each role; class/source standardization recomputed. Descriptive selection-minus-fit gaps; models/threshold fixed, excludes training variation and adaptive selection.", "decision": "Report gap estimates and limitations; worker does not tune or promote automatically. Evidence may motivate a separately preregistered controlled experiment without outer/protected outcomes"},
        "budget": {"inference_images": 19328, "maximum_new_fits": 0, "estimated_local_runtime_minutes": [20, 45], "stop": "One fixed checkpoint, two fixed roles, one inference per image; resumable exact-bound caches only"},
        "input_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): h for p, h in BOUND.items()},
        "code_sha256": {name: sha(ROOT / name) for name in CODE}, "prepared_sha256": {name: sha(OUTPUT / name) for name in names if name != "audit_plan.json"},
        "protected_or_outer_data_used": False, "test_or_hiba_inference": False, "training_started": False}
    immutable_json(OUTPUT / "audit_plan.json", plan)
    marker = {"status": "complete", "completed_at_utc": now(), "outputs_sha256": {name: sha(OUTPUT / name) for name in [*names, *["code_snapshot/" + n for n in CODE]]}, "scope": "Fixed original fit+inner selection only", "training_started": False}
    immutable_json(OUTPUT / "preparation_complete.json", marker)
    return marker


def verify_preparation():
    plan = read_json(OUTPUT / "audit_plan.json")
    marker = read_json(OUTPUT / "preparation_complete.json")
    if marker["status"] != "complete":
        raise ValueError("Preparation incomplete")
    fixed_bindings = {str(p.relative_to(ROOT)).replace("\\", "/"): h for p, h in BOUND.items()}
    if plan["input_sha256"] != fixed_bindings or set(plan["code_sha256"]) != set(CODE):
        raise ValueError("Prepared input/code scope is not the fixed audit")
    for name, expected in marker["outputs_sha256"].items():
        path = OUTPUT / name
        if not path.resolve().is_relative_to(OUTPUT.resolve()) or sha(path) != expected:
            raise ValueError(f"Prepared output changed: {name}")
    for name, expected in plan["code_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen audit code changed: {name}")
    for name, expected in plan["input_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    if plan["model_sha256"] != MODEL_SHA or plan["fixed_threshold"] != THRESHOLD or plan["inference"]["batch_size"] != 4:
        raise ValueError("Audit recipe/checkpoint/threshold changed")
    for role, (origin, count) in ROLES.items():
        expected = validate_frame(pd.read_csv(origin, low_memory=False), role)
        actual = validate_frame(pd.read_csv(OUTPUT / f"{role}_manifest.csv", low_memory=False), role)
        if len(actual) != count or not actual[IDENTITY].equals(expected[IDENTITY]):
            raise ValueError("Prepared identities differ from exact original role")
    return marker


def verify_inference(role):
    if role not in ROLES:
        raise ValueError("Only fixed inference roles supported")
    output = OUTPUT / role
    marker = read_json(output / "inference_complete.json")
    plan = read_json(output / "inference_plan.json")
    audit_plan = read_json(OUTPUT / "audit_plan.json")
    frame = validate_frame(pd.read_csv(OUTPUT / f"{role}_manifest.csv", low_memory=False), role)
    expected = {"audit_plan_sha256": sha(OUTPUT / "audit_plan.json"), "preparation_complete_sha256": sha(OUTPUT / "preparation_complete.json"),
                "model_sha256": MODEL_SHA, "manifest_sha256": sha(OUTPUT / f"{role}_manifest.csv"), "role": role, "images": len(frame),
                "recipe": audit_plan["inference"], "input_identity_sha256": fingerprint(frame[IDENTITY].to_dict("records")),
                "code_sha256": audit_plan["code_sha256"], "op_determinism": True, "training": False, "protected_data_used": False,
                "mixed_precision_policy": "mixed_float16", "tensorflow_version": TF_VERSION, "keras_version": KERAS_VERSION}
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Inference cache is not bound to the fixed current role/model/recipe")
    if marker["status"] != "complete" or marker["plan_fingerprint"] != fingerprint(plan):
        raise ValueError("Incomplete inference")
    if marker.get("images") != len(frame) or marker.get("lesions") != frame.lesion_id.nunique():
        raise ValueError("Inference completion counts differ")
    required = {"inference_plan.json", "image_predictions.csv", "predictions.csv", *[f"images_{start:06d}.npz" for start in range(0, len(frame), CHUNK_IMAGES)]}
    if not required.issubset(marker["outputs_sha256"]):
        raise ValueError("Inference completion lacks required chunks/predictions")
    for name, expected in marker["outputs_sha256"].items():
        path = output / name
        if not path.resolve().is_relative_to(output.resolve()) or sha(path) != expected:
            raise ValueError(f"Inference output changed: {name}")
    images = pd.read_csv(output / "image_predictions.csv", low_memory=False)
    lesions = pd.read_csv(output / "predictions.csv", low_memory=False)
    if not images[IDENTITY].equals(frame[IDENTITY]) or len(lesions) != frame.lesion_id.nunique() or lesions.lesion_id.duplicated().any():
        raise ValueError("Inference prediction rows differ from exact role identities")
    values = validate_probabilities(images[["direct_probability", *["diagnosis_probability_" + d for d in DIAGNOSES]]].to_numpy(), len(frame))
    expected_lesions = images.groupby("lesion_id")[["source", "target", "diagnosis", "split_group_id"]].first().sort_index()
    actual_lesions = lesions.set_index("lesion_id").sort_index()
    if not expected_lesions.equals(actual_lesions[expected_lesions.columns]):
        raise ValueError("Aggregated lesion identities differ")
    clipped = np.clip(values[:, 0].astype("float64"), 1e-6, 1-1e-6)
    scored = images.assign(logit=np.log(clipped/(1-clipped))).groupby("lesion_id").logit.mean().sort_index()
    predicted = (1 / (1 + np.exp(-scored.to_numpy()))).astype("float32")
    if not np.allclose(actual_lesions.direct_probability, predicted, atol=1e-7, rtol=0):
        raise ValueError("Canonical mean-logit lesion probabilities differ")
    return marker


def infer(role):
    if role not in ROLES:
        raise ValueError("Only exact fit/selection inference supported")
    verify_preparation()  # Guard before TensorFlow import or any image reads.
    audit_plan = read_json(OUTPUT / "audit_plan.json")
    manifest = OUTPUT / f"{role}_manifest.csv"
    frame = validate_frame(pd.read_csv(manifest, low_memory=False), role)
    if len(frame) != ROLES[role][1]:
        raise ValueError("Wrong fixed role image count")
    import tensorflow as tf
    import train_multitask as training
    runtime = training.configure_runtime("on")
    if tf.__version__ != TF_VERSION or tf.keras.__version__ != KERAS_VERSION or runtime["mixed_precision_policy"] != "mixed_float16":
        raise RuntimeError("Use the original fixed TF2.21.0/Keras3.15.1/mixed_float16 runtime")
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Audit inference requires existing local GPU")
    training.set_random_seeds(42)
    tf.config.experimental.enable_op_determinism()
    encoder = unknown_metadata_encoder(read_json(RUN / "metadata_schema.json"), training.MetadataEncoder)
    output = OUTPUT / role
    output.mkdir(exist_ok=True)
    plan = {"audit_plan_sha256": sha(OUTPUT / "audit_plan.json"), "preparation_complete_sha256": sha(OUTPUT / "preparation_complete.json"),
            "model_sha256": MODEL_SHA, "manifest_sha256": sha(manifest), "role": role, "images": len(frame),
            "recipe": audit_plan["inference"], "tensorflow_version": tf.__version__, "keras_version": tf.keras.__version__,
            "mixed_precision_policy": runtime["mixed_precision_policy"], "input_identity_sha256": fingerprint(frame[IDENTITY].to_dict("records")),
            "code_sha256": audit_plan["code_sha256"], "op_determinism": True, "training": False, "protected_data_used": False}
    if (output / "inference_plan.json").exists():
        if read_json(output / "inference_plan.json") != plan:
            raise ValueError("Resumption inputs/runtime changed")
    else:
        immutable_json(output / "inference_plan.json", plan)
    if (output / "inference_complete.json").exists():
        return verify_inference(role)
    model = tf.keras.models.load_model(MODEL, compile=False)
    parts, chunk_names = [], []
    for start in range(0, len(frame), CHUNK_IMAGES):
        rows = frame.iloc[start:start + CHUNK_IMAGES]
        path = output / f"images_{start:06d}.npz"
        key = fingerprint({"plan": plan, "start": start, "identities": rows[IDENTITY].to_dict("records")})
        verify_image_bytes(rows)
        if path.exists():
            values = read_chunk(path, key, len(rows), 9)
        else:
            ds = training.build_dataset(prepare_training_frame(rows), encoder, 300, BATCH_SIZE,
                training=False, data_workers=2, seed=42, prefetch_batches=1, mask_metadata=True)
            direct, diagnosis = training.unpack_predictions(model, model.predict(ds, verbose=0))
            values = validate_probabilities(np.column_stack((direct, diagnosis)), len(rows))
            verify_image_bytes(rows)
            save_chunk(path, values, key)
        parts.append(validate_probabilities(values, len(rows)))
        chunk_names.append(path.name)
        save_json(output / "status.json", {"images_done": start + len(rows), "images_total": len(frame), "updated_at_utc": now()})
        print(f"{role}: {start + len(rows)}/{len(frame)}", flush=True)
    values = np.concatenate(parts)
    lesions = lesion_predictions(frame, values, training.aggregate_predictions_by_lesion)
    images = frame.copy()
    images["direct_probability"] = values[:, 0]
    for i, name in enumerate(DIAGNOSES):
        images["diagnosis_probability_" + name] = values[:, i + 1]
    if role == "fit":
        extra = frame.groupby("lesion_id")[["selected_checkpoint_lesion_draws", "selected_checkpoint_group_draws"]].first().reset_index()
        lesions = lesions.merge(extra, on="lesion_id", validate="one_to_one")
    save_csv(images, output / "image_predictions.csv")
    save_csv(lesions, output / "predictions.csv")
    verify_preparation()
    names = ["inference_plan.json", "image_predictions.csv", "predictions.csv", *chunk_names]
    marker = {"status": "complete", "completed_at_utc": now(), "plan_fingerprint": fingerprint(plan), "images": len(frame), "lesions": len(lesions),
              "outputs_sha256": {name: sha(output / name) for name in names}, "protected_data_used": False, "training_started": False}
    immutable_json(output / "inference_complete.json", marker)
    return marker


def metrics(frame, threshold=THRESHOLD, weights=None):
    if not len(frame):
        return {"rows": 0}
    y = frame.target.to_numpy(dtype=int)
    p = frame.direct_probability.to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid raw probabilities")
    clipped = np.clip(p, 1e-6, 1-1e-6)
    w = np.ones(len(frame)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid metric weights")
    loss = -(y * np.log(clipped) + (1-y) * np.log1p(-clipped))
    pred = p >= threshold
    mean = lambda a, mask: float(np.average(a[mask], weights=w[mask])) if w[mask].sum() else None
    neg, pos = y == 0, y == 1
    b0, b1 = mean(loss, neg), mean(loss, pos)
    return {"rows": len(frame), "positives": int(pos.sum()), "prevalence": float(pos.mean()), "BCE": float(np.average(loss, weights=w)),
            "Brier": float(np.average((p-y)**2, weights=w)), "class_balanced_BCE": (b0+b1)/2 if b0 is not None and b1 is not None else None,
            "negative_BCE": b0, "positive_BCE": b1, "ROC_AUC": float(roc_auc_score(y, p, sample_weight=w)) if w[pos].sum() and w[neg].sum() else None,
            "average_precision": float(average_precision_score(y, p, sample_weight=w)) if w[pos].sum() and w[neg].sum() else None,
            "sensitivity": mean(pred.astype(float), pos), "specificity": mean((~pred).astype(float), neg),
            "threshold": threshold, "confusion_matrix": [[int((neg & ~pred).sum()), int((neg & pred).sum())], [int((pos & ~pred).sum()), int((pos & pred).sum())]]}


def standardized(frame, weights=None):
    w = np.ones(len(frame)) if weights is None else np.asarray(weights, dtype=float)
    y = frame.target.to_numpy(dtype=int)
    p = frame.direct_probability.to_numpy(dtype=float)
    clipped = np.clip(p, 1e-6, 1-1e-6)
    loss = -(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
    bce, brier, sens, spec = [], [], [], []
    for source in SOURCES:
        for target in (0, 1):
            mask = frame.source.eq(source).to_numpy() & (y == target)
            if w[mask].sum() <= 0:
                return None
            bce.append(float(np.average(loss[mask], weights=w[mask])))
            brier.append(float(np.average((p[mask]-y[mask])**2, weights=w[mask])))
            (sens if target else spec).append(float(np.average((p[mask] >= THRESHOLD) if target else (p[mask] < THRESHOLD), weights=w[mask])))
    return {"source_class_balanced_BCE": float(np.mean(bce)), "source_class_balanced_Brier": float(np.mean(brier)), "macro_sensitivity": float(np.mean(sens)), "macro_specificity": float(np.mean(spec))}


def bootstrap_gap(fit, selection, repetitions=BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    """Cluster bootstrap, source-stratified, independently resampled by role."""
    rng = np.random.default_rng(seed)
    frames = [fit.reset_index(drop=True), selection.reset_index(drop=True)]
    grouping = []
    for frame in frames:
        strata = []
        for source in SOURCES:
            ix = np.flatnonzero(frame.source.eq(source).to_numpy())
            groups, inverse = np.unique(frame.iloc[ix].split_group_id.astype(str), return_inverse=True)
            strata.append((ix, inverse, len(groups)))
        grouping.append(strata)
    point_fit, point_sel = standardized(frames[0]), standardized(frames[1])
    if point_fit is None or point_sel is None:
        return {"status": "insufficient_source_class_support", "replicates": 0}
    samples = {key: [] for key in point_fit}
    for _ in range(repetitions):
        vals = []
        for frame, strata in zip(frames, grouping):
            weight = np.zeros(len(frame))
            for ix, inverse, n in strata:
                if n:
                    mult = np.bincount(rng.integers(0, n, size=n), minlength=n)
                    weight[ix] = mult[inverse]
            vals.append(standardized(frame, weight))
        if any(v is None for v in vals):
            continue
        for key in samples:
            samples[key].append(vals[1][key] - vals[0][key])
    return {"status": "descriptive", "replicates_requested": repetitions, "replicates_valid": len(next(iter(samples.values()))), "direction": "selection_minus_fit", "metrics": {key: {"point": point_sel[key]-point_fit[key], "percentile_95_interval": np.quantile(value, [.025,.975]).tolist() if value else None} for key,value in samples.items()}}


def analyze():
    verify_preparation()
    for role in ROLES:
        verify_inference(role)
    result = {"status": "complete", "completed_at_utc": now(), "fixed_threshold": THRESHOLD, "by_unit": {}}
    for unit, filename in [("image", "image_predictions.csv"), ("recorded_lesion", "predictions.csv")]:
        fit = pd.read_csv(OUTPUT / "fit" / filename, low_memory=False)
        selection = pd.read_csv(OUTPUT / "selection" / filename, low_memory=False)
        groups = {"all_fit": fit, "drawn_group_fit": fit.loc[fit.selected_checkpoint_group_draws.gt(0)], "never_drawn_group_fit": fit.loc[fit.selected_checkpoint_group_draws.eq(0)], "selection": selection}
        column = "selected_checkpoint_image_draws" if unit == "image" else "selected_checkpoint_lesion_draws"
        groups["directly_drawn_unit_fit"] = fit.loc[fit[column].gt(0)]
        groups["never_drawn_unit_fit"] = fit.loc[fit[column].eq(0)]
        result["by_unit"][unit] = {"cohorts": {name: {"overall": metrics(frame), "by_source": {source: metrics(group) for source, group in frame.groupby("source")}, "by_source_class": [{"source": source, "target": int(target), **metrics(group)} for (source, target), group in frame.groupby(["source", "target"])], "standardized": standardized(frame)} for name, frame in groups.items()}}
        if unit == "recorded_lesion":
            result["by_unit"][unit]["bootstrap_selection_minus_fit"] = {name: bootstrap_gap(groups[name], selection) for name in ["all_fit", "drawn_group_fit", "never_drawn_group_fit", "directly_drawn_unit_fit"]}
    result["limitations"] = ["The checkpoint and logged threshold were selected using this inner-selection cohort: optimistic development diagnostics, not fresh validation or confirmation.", "No inference augmentation/dropout; training epoch metrics are not directly comparable to these deterministic metrics.", "All-fit includes units never drawn before the selected checkpoint. Drawn groups may contain undrawn images/lesions; schedule exposure does not certify every optimizer update used that image.", "Patient IDs are missing in some sources; recorded lesion/known-patient grouping does not certify patient independence.", "AP and unbalanced BCE/Brier depend on prevalence/case mix; source/class standardization controls those margins only, not latent morphology/acquisition/label quality.", "Descriptive bootstrap intervals hold checkpoint/threshold fixed and omit training variation, adaptive selection, and unidentified patient clustering.", "A large gap is compatible with memorization or domain/case-mix shift; poor fit is compatible with underoptimization, regularization, labels or capacity. Neither establishes a unique cause."]
    immutable_json(OUTPUT / "analysis.json", result)
    paths = [OUTPUT / "analysis.json", OUTPUT / "audit_plan.json", OUTPUT / "preparation_complete.json", *[OUTPUT / role / "inference_complete.json" for role in ROLES]]
    immutable_json(OUTPUT / "analysis_complete.json", {"status": "complete", "completed_at_utc": now(), "outputs_sha256": {str(p.relative_to(OUTPUT)): sha(p) for p in paths}, "protected_data_used": False, "training_started": False})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--infer", choices=tuple(ROLES))
    modes.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    from run_clean_panderm_review import execution_lock
    with execution_lock(OUTPUT):
        result = prepare() if args.prepare else infer(args.infer) if args.infer else analyze()
    print(json.dumps({k: v for k, v in result.items() if k in {"status", "images", "lesions"}}, ensure_ascii=True))


if __name__ == "__main__":
    main()
