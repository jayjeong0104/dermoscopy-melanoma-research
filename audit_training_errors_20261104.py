"""Training-only, grouped-OOF error audit for a single bounded intervention.

Rules are fixed before OOF predictions exist. No calibration/scoring/test cohort
is read here. The audit supplies a training hypothesis, not a performance claim.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import fisher_exact
from sklearn.metrics import average_precision_score, roc_auc_score

from artifact_io import save_csv
from compare_model_runs import file_hash
from foundation_common import ROOT, KEYS, fingerprint, lesion_metadata, runtime_path, save_json


RULES = {
    "version": 1,
    "candidate_priority": "Capped OOF hard-negative exposure if every prespecified gate passes; no automatic preprocessing fallback.",
    "folds": [0, 1],
    "minimum_source_fold_positives": 10,
    "minimum_source_fold_negatives": 30,
    "minimum_source_fold_roc_auc": 0.65,
    "minimum_sources_passing_in_both_folds": 2,
    "minimum_total_false_positives": 100,
    "minimum_lookalike_fraction_of_false_positives": 0.60,
    "minimum_source_false_positives": 20,
    "minimum_source_lookalike_fraction": 0.50,
    "minimum_sources_with_lookalike_concentration": 2,
    "allowed_diagnoses": ["NV", "BKL"],
    "maximum_weight": 2,
    "maximum_weighted_negative_fraction_per_source": 0.20,
    "maximum_weighted_eligible_fraction_per_source_diagnosis": 0.20,
    "hardness": "Within each OOF-fold/source/diagnosis, ascending probability rank percentile (average ties); pool folds within source/diagnosis; sort descending percentile then source/lesion identity. Never rank across source or diagnostic strata by raw probability.",
    "audit_threshold": "Each model's fixed 95% recall threshold from its inner selection cohort; descriptive only. OOF groups did not select checkpoints or thresholds.",
    "geometry": {"thumbnail_long_edge": 96, "dark_rgb_max": 20,
        "border_band_fraction": 0.10, "large_aspect_ratio": 1.20,
        "high_dark_fraction": 0.15, "high_border_dark_fraction": 0.50,
        "minimum_negatives_per_exposure_group": 30,
        "minimum_false_positive_rate_difference": 0.10,
        "minimum_sources_consistent_both_folds": 2},
    "geometry_caveat": "Secondary within-source/fold associations cannot establish shortcut causation. No automatic crop or resize experiment is selected without separately documented context preservation evidence.",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def local(root, value):
    path = runtime_path(str(value))
    return path if path.is_absolute() else root / path


def fit_only(frame):
    needed = {"source", "image_id", "lesion_id", "split_group_id", "target",
              "diagnosis", "diagnosis_label_available", "melanoma_label", "sha256",
              "image_path", "width", "height", "original_fold", "study_role"}
    if needed - set(frame):
        raise ValueError(f"Missing fitting columns: {sorted(needed-set(frame))}")
    if frame.empty or not frame.study_role.eq("fit").all() or not frame.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Audit accepts only original-training fitting rows, never selection/outer rows.")
    if frame[list(needed - {"image_path"})].isna().any().any():
        raise ValueError("Missing fitting identities or supervision.")
    if frame.duplicated(["source", "image_id"]).any():
        raise ValueError("Duplicate fitting image identity.")
    if not frame.target.isin([0, 1]).all() or not frame.target.eq(frame.melanoma_label).all():
        raise ValueError("Explicit binary labels disagree.")
    if not frame.diagnosis_label_available.isin([0, 1]).all():
        raise ValueError("Invalid diagnosis mask.")
    supported = frame.diagnosis_label_available.eq(1)
    if not frame.loc[supported, "target"].eq(frame.loc[supported, "diagnosis"].eq("MEL").astype(int)).all():
        raise ValueError("Supervised diagnoses conflict with binary labels.")
    if frame.groupby("split_group_id").source.nunique().gt(1).any():
        raise ValueError("A fitting group spans source namespaces.")
    lesion_metadata(frame)
    if frame.groupby(["source", "lesion_id"]).diagnosis_label_available.nunique().gt(1).any():
        raise ValueError("Within-lesion diagnosis supervision conflicts.")
    if not frame.sha256.astype(str).str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError("Invalid source image content hash.")
    return frame.sort_values(["source", "image_id"]).reset_index(drop=True)


def validate_predictions(images, predictions):
    meta = lesion_metadata(images)
    supervision = images.groupby(["source", "lesion_id"], sort=True).diagnosis_label_available.first().reset_index()
    meta = meta.merge(supervision, on=["source", "lesion_id"], validate="one_to_one")
    required = KEYS + ["direct_probability", "oof_fold", "audit_threshold", "prediction"]
    if set(required) - set(predictions) or predictions[required].isna().any().any():
        raise ValueError("Incomplete OOF predictions.")
    if predictions.duplicated(["source", "lesion_id"]).any():
        raise ValueError("Duplicate OOF lesion.")
    result = meta.merge(predictions[required], on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not result._merge.eq("both").all():
        raise ValueError("OOF coverage/identities/labels differ from fitting lesions.")
    result = result.drop(columns="_merge")
    if set(result.oof_fold.unique()) != set(RULES["folds"]):
        raise ValueError("OOF predictions require exactly the two frozen folds.")
    if result.groupby("split_group_id").oof_fold.nunique().gt(1).any():
        raise ValueError("OOF folds split a known patient/lesion group.")
    for column in ["direct_probability", "audit_threshold"]:
        values = result[column].to_numpy(float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Invalid probability or diagnostic threshold.")
    if not result.prediction.isin([0, 1]).all() or not result.prediction.eq(
            result.direct_probability.ge(result.audit_threshold).astype(int)).all():
        raise ValueError("OOF decisions do not reproduce their frozen thresholds.")
    if result.groupby("oof_fold").audit_threshold.nunique().gt(1).any():
        raise ValueError("Each OOF model must have one fixed diagnostic threshold.")
    result["false_positive"] = result.target.eq(0) & result.prediction.eq(1)
    result["false_negative"] = result.target.eq(1) & result.prediction.eq(0)
    result["eligible_lookalike"] = (result.target.eq(0) & result.diagnosis.isin(RULES["allowed_diagnoses"])
                                     & result.diagnosis_label_available.eq(1))
    return result


def verify_oof_evidence(root, images, predictions, evidence):
    from development_evaluation import fit_recall_threshold
    from run_siim_diversity_study import verify_marker
    if evidence.get("prediction_provider") != "fresh_imagenet_b1_group_oof" or evidence.get("project_warm_start") is not False:
        raise ValueError("Only fresh ImageNet B1 OOF models are permitted by this audit.")
    if evidence.get("audit_plan_sha256") != file_hash(root / "audit_plan.json"):
        raise ValueError("OOF evidence differs from the frozen audit plan.")
    folds = evidence.get("folds", [])
    if len(folds) != 2 or {int(x["fold"]) for x in folds} != set(RULES["folds"]):
        raise ValueError("Missing fixed OOF fold evidence.")
    all_ids = set(zip(images.source, images.image_id))
    all_groups = set(images.split_group_id)
    records, inputs, image_parts = [], {}, []
    for spec in folds:
        frames, manifests = {}, {}
        for role in ["training", "selection", "scored"]:
            path = local(root, spec[f"{role}_manifest"])
            frame = pd.read_csv(path, low_memory=False)
            # Fold role columns may be changed by the trainer; original fitting identity is authoritative.
            if frame.duplicated(["source", "image_id"]).any():
                raise ValueError("Duplicate OOF fold image.")
            ref = images[["source", "image_id", "lesion_id", "split_group_id", "target", "sha256"]]
            got = frame[ref.columns]
            check = got.merge(ref, on=list(ref.columns), how="left", indicator=True, validate="one_to_one")
            if not check._merge.eq("both").all():
                raise ValueError("OOF fold includes a nonfitting image or changed identity/label/hash.")
            frames[role] = frame
            manifests[role] = set(frame.split_group_id)
            inputs[str(path)] = file_hash(path)
        if any(manifests[a] & manifests[b] for a, b in [("training", "selection"), ("training", "scored"), ("selection", "scored")]):
            raise ValueError("OOF fitting/selection/scoring group leakage.")
        if set.union(*manifests.values()) != all_groups:
            raise ValueError("OOF fold does not partition the complete fitting pool.")
        union_ids = set().union(*(set(zip(f.source, f.image_id)) for f in frames.values()))
        if union_ids != all_ids or sum(len(x) for x in frames.values()) != len(images):
            raise ValueError("OOF fold image coverage differs from the fitting pool.")
        scored = predictions.loc[predictions.oof_fold.eq(spec["fold"])]
        if set(scored.split_group_id) != manifests["scored"]:
            raise ValueError("Prediction fold differs from its excluded model groups.")
        if spec.get("initialization") != "imagenet":
            raise ValueError("OOF fold is not ImageNet initialized.")
        for label in ["checkpoint", "training_complete"]:
            path = local(root, spec[f"{label}_path"])
            if file_hash(path) != spec[f"{label}_sha256"]:
                raise ValueError(f"OOF {label} content changed.")
            inputs[str(path)] = spec[f"{label}_sha256"]
        marker_path = local(root, spec["training_complete_path"])
        verify_marker(marker_path.parent, marker_path.name)
        fold_root = marker_path.parent
        for role in ["selection", "oof"]:
            verify_marker(fold_root / role, "inference_complete.json")
        oof_complete = fold_root / "oof/inference_complete.json"
        if file_hash(oof_complete) != spec["oof_inference_complete_sha256"]:
            raise ValueError("OOF inference completion changed.")
        selection_path = fold_root / "selection/predictions.csv"
        if file_hash(selection_path) != spec["selection_predictions_sha256"]:
            raise ValueError("Selection predictions changed.")
        inner = pd.read_csv(selection_path)
        threshold = fit_recall_threshold(inner.target, inner.direct_probability, .95)
        if not np.isclose(threshold, spec["diagnostic_threshold"], rtol=0, atol=1e-12) or not np.allclose(
                scored.audit_threshold, threshold, rtol=0, atol=1e-12):
            raise ValueError("OOF thresholds do not match the inner-selection-only diagnostic policy.")
        origin = pd.read_csv(fold_root / "oof/predictions.csv")
        left = scored[KEYS + ["direct_probability"]].sort_values(KEYS).reset_index(drop=True)
        right = origin[KEYS + ["direct_probability"]].sort_values(KEYS).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=0, atol=1e-12)
        except AssertionError as error:
            raise ValueError("Concatenated OOF probabilities differ from their completed source inference.") from error
        image_parts.append(pd.read_csv(fold_root / "oof/image_predictions.csv").assign(oof_fold=int(spec["fold"])))
        for path in [oof_complete, selection_path, fold_root / "oof/predictions.csv", fold_root / "oof/image_predictions.csv"]:
            inputs[str(path)] = file_hash(path)
        records.append({"fold": int(spec["fold"]),
            "group_counts": {key: len(value) for key, value in manifests.items()},
            "checkpoint_sha256": spec["checkpoint_sha256"], "scored_groups_excluded_from_fit_and_selection": True})
    image_path = root / "oof_image_predictions.csv"
    left = pd.read_csv(image_path).sort_values(["source", "image_id"]).reset_index(drop=True)
    right = pd.concat(image_parts, ignore_index=True).sort_values(["source", "image_id"]).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=0, atol=1e-12)
    except AssertionError as error:
        raise ValueError("Concatenated image OOF predictions differ from their completed source inference.") from error
    if set(zip(left.source, left.image_id)) != all_ids or len(left) != len(images):
        raise ValueError("Image OOF inference coverage differs from fitting pool.")
    inputs[str(image_path)] = file_hash(image_path)
    return {"folds": records, "inputs_sha256": inputs}


def pixel_descriptors(image):
    rgb = image.convert("RGB")
    rgb.thumbnail((RULES["geometry"]["thumbnail_long_edge"],) * 2, Image.Resampling.BILINEAR)
    pixels = np.asarray(rgb)
    dark = pixels.max(axis=2) <= RULES["geometry"]["dark_rgb_max"]
    h, w = dark.shape
    by, bx = max(1, int(math.ceil(h * .10))), max(1, int(math.ceil(w * .10)))
    border = np.zeros_like(dark, dtype=bool)
    border[:by] = border[-by:] = True
    border[:, :bx] = border[:, -bx:] = True
    return {"dark_fraction": float(dark.mean()), "border_dark_fraction": float(dark[border].mean())}


def describe_image(record):
    path = runtime_path(record["image_path"])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"Fitting image changed: {record['source']}/{record['image_id']}")
    with Image.open(io.BytesIO(content)) as image:
        if image.size != (int(record["width"]), int(record["height"])):
            raise ValueError("Source image dimensions differ from manifest.")
        values = pixel_descriptors(image)
    return {key: record[key] for key in ["source", "image_id", "lesion_id", "sha256", "width", "height"]} | values


def descriptors(root, images, workers=4):
    cache = root / "descriptor_chunks"
    cache.mkdir(exist_ok=True)
    chunks = []
    for start in range(0, len(images), 256):
        rows = images.iloc[start:start + 256]
        path, marker = cache / f"images_{start:06d}.csv", cache / f"images_{start:06d}.json"
        identity = fingerprint(rows[["source", "image_id", "lesion_id", "sha256", "width", "height"]].to_dict("records"))
        if marker.exists():
            saved = read_json(marker)
            if saved["input_fingerprint"] != identity or saved["rules"] != RULES["geometry"] or file_hash(path) != saved["sha256"]:
                raise ValueError("Descriptor cache changed.")
            frame = pd.read_csv(path)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                frame = pd.DataFrame(executor.map(describe_image, rows.to_dict("records")))
            save_csv(frame, path)
            save_json(marker, {"input_fingerprint": identity, "rules": RULES["geometry"], "sha256": file_hash(path)})
        chunks.append(frame)
        save_json(root / "audit_status.json", {"phase": "training_only_descriptors", "images_complete": start + len(rows), "images_total": len(images), "updated_at": now()})
        print(f"Verified fitting descriptors {start+len(rows)}/{len(images)}", flush=True)
    result = pd.concat(chunks, ignore_index=True)
    if len(result) != len(images):
        raise ValueError("Incomplete image descriptors.")
    return result


def aggregate_descriptors(images, values):
    keys = ["source", "image_id", "lesion_id", "sha256", "width", "height"]
    merged = images[keys].merge(values, on=keys, how="outer", indicator=True, validate="one_to_one")
    if not merged._merge.eq("both").all():
        raise ValueError("Descriptor identities do not match fitting images.")
    merged["aspect_ratio"] = np.maximum(merged.width / merged.height, merged.height / merged.width)
    merged["pixel_count"] = merged.width * merged.height
    result = merged.groupby(["source", "lesion_id"], sort=True)[[
        "dark_fraction", "border_dark_fraction", "aspect_ratio", "pixel_count"]].mean().reset_index()
    result["high_dark"] = result.dark_fraction.ge(RULES["geometry"]["high_dark_fraction"])
    result["high_border_dark"] = result.border_dark_fraction.ge(RULES["geometry"]["high_border_dark_fraction"])
    result["non_square"] = result.aspect_ratio.ge(RULES["geometry"]["large_aspect_ratio"])
    return result


def metrics(frame):
    y, p = frame.target.to_numpy(int), frame.direct_probability.to_numpy(float)
    positive, negative = y == 1, y == 0
    fp, fn = int(frame.false_positive.sum()), int(frame.false_negative.sum())
    tp, tn = int(positive.sum()) - fn, int(negative.sum()) - fp
    sensitivity = tp / int(positive.sum()) if positive.any() else None
    specificity = tn / int(negative.sum()) if negative.any() else None
    return {"lesion_ids": len(frame), "positive_ids": int(positive.sum()), "negative_ids": int(negative.sum()),
        "known_groups": int(frame.split_group_id.nunique()), "true_positive": tp, "false_negative": fn,
        "false_positive": fp, "true_negative": tn, "sensitivity": sensitivity, "specificity": specificity,
        "accuracy": (tp+tn)/len(frame), "balanced_accuracy": (sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
        "precision": tp/(tp+fp) if tp+fp else 0.,
        "pr_auc_ap": float(average_precision_score(y, p)) if positive.any() and negative.any() else None,
        "roc_auc": float(roc_auc_score(y, p)) if positive.any() and negative.any() else None,
        "confusion_matrix": [[tn, fp], [fn, tp]]}


def geometry_associations(frame):
    rows = []
    for (fold, source), subset in frame.loc[frame.target.eq(0)].groupby(["oof_fold", "source"], sort=True):
        for feature in ["high_dark", "high_border_dark", "non_square"]:
            exposed, comparison = subset.loc[subset[feature]], subset.loc[~subset[feature]]
            a, b = int(exposed.false_positive.sum()), len(exposed)-int(exposed.false_positive.sum())
            c, d = int(comparison.false_positive.sum()), len(comparison)-int(comparison.false_positive.sum())
            difference = a/(a+b)-c/(c+d) if a+b and c+d else None
            sufficient = min(a+b, c+d) >= RULES["geometry"]["minimum_negatives_per_exposure_group"]
            rows.append({"fold": int(fold), "source": source, "feature": feature,
                "exposed_negatives": a+b, "comparison_negatives": c+d,
                "exposed_false_positives": a, "comparison_false_positives": c,
                "false_positive_rate_difference": difference,
                "fisher_p_two_sided_descriptive": float(fisher_exact([[a,b],[c,d]]).pvalue) if a+b and c+d else None,
                "association_screen_pass": bool(sufficient and difference is not None and difference >= RULES["geometry"]["minimum_false_positive_rate_difference"])})
    repeated = {}
    for feature in ["high_dark", "high_border_dark", "non_square"]:
        passed = [source for source in sorted(frame.source.unique()) if all(
            any(x["source"] == source and x["fold"] == fold and x["feature"] == feature and x["association_screen_pass"] for x in rows)
            for fold in RULES["folds"])]
        repeated[feature] = {"sources_consistent_both_folds": passed,
            "passes_association_screen": len(passed) >= RULES["geometry"]["minimum_sources_consistent_both_folds"],
            "causal_effect_established": False, "lesion_context_preservation_established": False}
    return {"within_source_fold": rows, "repeatability": repeated, "automatic_intervention": False,
            "limitation": "Associations are descriptive and not multiplicity-adjusted; patient clustering and unmeasured case mix can explain them. Image borders are not lesion segmentations."}


def hard_negative_gate(frame):
    by_fold = []
    for (fold, source), group in frame.groupby(["oof_fold", "source"], sort=True):
        report = metrics(group)
        passes = (report["positive_ids"] >= RULES["minimum_source_fold_positives"] and
                  report["negative_ids"] >= RULES["minimum_source_fold_negatives"] and
                  report["roc_auc"] is not None and report["roc_auc"] >= RULES["minimum_source_fold_roc_auc"])
        by_fold.append({"fold": int(fold), "source": source, "passes_useful_ranking": bool(passes), **report})
    useful = [source for source in sorted(frame.source.unique()) if all(any(
        x["fold"] == fold and x["source"] == source and x["passes_useful_ranking"] for x in by_fold) for fold in RULES["folds"])]
    source_concentration = []
    for source, group in frame.groupby("source", sort=True):
        fp = int(group.false_positive.sum())
        lookalike = int((group.false_positive & group.eligible_lookalike).sum())
        proportion = lookalike/fp if fp else 0.
        source_concentration.append({"source": source, "false_positives": fp, "eligible_lookalike_false_positives": lookalike,
            "fraction": proportion, "passes_concentration": bool(fp >= RULES["minimum_source_false_positives"] and proportion >= RULES["minimum_source_lookalike_fraction"])})
    fp = int(frame.false_positive.sum())
    lookalike = int((frame.false_positive & frame.eligible_lookalike).sum())
    gates = {"useful_within_source_ranking_in_both_folds": len(useful) >= RULES["minimum_sources_passing_in_both_folds"],
        "sufficient_false_positives": fp >= RULES["minimum_total_false_positives"],
        "lookalikes_explain_overall_false_positives": bool(fp and lookalike/fp >= RULES["minimum_lookalike_fraction_of_false_positives"]),
        "lookalikes_explain_multiple_sources": sum(x["passes_concentration"] for x in source_concentration) >= RULES["minimum_sources_with_lookalike_concentration"]}
    return {"passes": all(gates.values()), "criteria": gates, "useful_ranking_sources": useful,
        "fold_source_metrics": by_fold, "source_concentration": source_concentration,
        "false_positive_count": fp, "eligible_lookalike_false_positive_count": lookalike,
        "eligible_lookalike_fraction": lookalike/fp if fp else 0.}


def negative_weights(frame):
    result = frame[KEYS + ["diagnosis", "diagnosis_label_available", "oof_fold", "direct_probability", "eligible_lookalike"]].copy()
    result["weight"] = 1
    result["hardness_percentile"] = np.nan
    eligible = result.eligible_lookalike
    result.loc[eligible, "hardness_percentile"] = result.loc[eligible].groupby(
        ["oof_fold", "source", "diagnosis"]).direct_probability.rank(method="average", pct=True)
    for (source, diagnosis), group in result.loc[eligible].groupby(["source", "diagnosis"], sort=True):
        count = math.floor(len(group) * RULES["maximum_weighted_eligible_fraction_per_source_diagnosis"])
        chosen = group.sort_values(["hardness_percentile", "source", "lesion_id"], ascending=[False, True, True]).head(count).index
        result.loc[chosen, "weight"] = 2
    for source, group in result.groupby("source", sort=True):
        limit = math.floor(int(group.target.eq(0).sum()) * RULES["maximum_weighted_negative_fraction_per_source"])
        if int(group.weight.eq(2).sum()) > limit:
            raise ValueError("Hard-negative source cap exceeded.")
    if result.loc[result.weight.eq(2), "eligible_lookalike"].eq(False).any():
        raise ValueError("Invalid hard-negative supervision.")
    return result.sort_values(["source", "lesion_id"]).reset_index(drop=True)


def run(root, workers=4):
    root = Path(root)
    if (root / "audit_complete.json").exists():
        complete = read_json(root / "audit_complete.json")
        for name, expected in complete["outputs_sha256"].items():
            if file_hash(root / name) != expected:
                raise ValueError("Completed audit artifact changed.")
        if complete["code_sha256"] != file_hash(Path(__file__)):
            raise ValueError("Completed audit code changed.")
        print("Completed training-only audit verified.", flush=True)
        return read_json(root / "audit_decision.json")
    plan = read_json(root / "audit_plan.json")
    expected = plan.get("audit_rules", plan.get("rules"))
    if expected != RULES:
        raise ValueError("Audit rules were not frozen exactly before OOF training.")
    code_hashes = plan.get("code_sha256", {})
    if code_hashes.get(Path(__file__).name) != file_hash(Path(__file__)):
        raise ValueError("Audit module differs from pre-OOF frozen source.")
    images = fit_only(pd.read_csv(root / "fit_manifest.csv", low_memory=False))
    predictions = validate_predictions(images, pd.read_csv(root / "oof_predictions.csv"))
    integrity = verify_oof_evidence(root, images, predictions, read_json(root / "oof_evidence.json"))
    image_values = descriptors(root, images, workers)
    frame = predictions.merge(aggregate_descriptors(images, image_values), on=["source", "lesion_id"], validate="one_to_one")
    gate = hard_negative_gate(frame)
    geometry = geometry_associations(frame)
    weights = negative_weights(frame) if gate["passes"] else frame[KEYS].assign(weight=1)
    save_csv(image_values, root / "image_descriptors.csv")
    save_csv(frame, root / "audited_lesions.csv")
    save_csv(weights, root / "hard_negative_weights.csv")
    review = frame.loc[frame.false_positive | frame.false_negative].copy()
    review["expert_review_status"] = "not_reviewed"
    review["label_change_authorized"] = False
    save_csv(review, root / "training_expert_review_queue.csv")
    report = {"completed_at": now(), "scope": "Training-fitting pool only; actual fresh-ImageNet B1 grouped out-of-fold image models.",
        "rules": RULES, "metrics_descriptive": metrics(frame), "hard_negative_gate": gate, "geometry": geometry,
        "by_source": {name: metrics(g) for name, g in frame.groupby("source", sort=True)},
        "by_diagnosis": {name: metrics(g) for name, g in frame.groupby("diagnosis", sort=True)},
        "source_resolution_images": images.groupby(["source", "width", "height", "target"]).size().rename("images").reset_index().to_dict("records"),
        "weighted_lesions": int(weights.weight.eq(2).sum()), "images_verified": len(images), "integrity": integrity,
        "labels_modified": False, "image_files_modified": False, "outer_validation_or_test_used": False,
        "limitations": ["OOF models never fit or select on their scored groups, but the inner selection cohort selects the checkpoint and descriptive threshold; this is not independent threshold calibration.",
            "The two complementary OOF models differ from the final matched model; their error distribution supports a hypothesis, not a promised gain.",
            "Known patient/lesion groups remain intact. Missing patient IDs and DERM image-level lesion proxies prevent a complete patient-independence claim.",
            "Dataset diagnoses have not been re-adjudicated by clinicians. Mining is restricted to supported NV/BKL labels, weights are capped, and no label is changed.",
            "Multiple photos are averaged for geometry; framing associations do not prove a shortcut or preservation of lesion tissue.",
            "Historical hard-negative mining failed using the exposed project checkpoint and in-sample scores. This audit uses fresh held-out-group image-model predictions and a clean operating-point selection policy."]}
    save_json(root / "audit_report.json", report)
    outputs = ["image_descriptors.csv", "audited_lesions.csv", "hard_negative_weights.csv", "training_expert_review_queue.csv", "audit_report.json"]
    inputs = [root / x for x in ["audit_plan.json", "fit_manifest.csv", "oof_predictions.csv", "oof_image_predictions.csv", "oof_evidence.json"]]
    save_json(root / "audit_complete.json", {"status": "complete", "code_sha256": file_hash(Path(__file__)),
        "input_sha256": {p.name: file_hash(p) for p in inputs},
        "outputs_sha256": {name: file_hash(root / name) for name in outputs}})
    decision = {"candidate_kind": "capped_hard_negative" if gate["passes"] else "none",
        "training_only": True, "scored_or_calibration_data_used": False,
        "audit_candidate_gate_passed": bool(gate["passes"]),
        "hypothesis": "A modest increase in exposure to non-melanoma lookalikes identified by training-only held-out-group image models improves specificity at preserved melanoma sensitivity.",
        "single_changed_factor": "Within fixed source/class quotas and bounded patient/lesion contributions, increase eligible OOF-hard NV/BKL lesion weights from 1 to 2, capped at 20%; all other training, selection, and calibration policies match.",
        "audit_complete_sha256": file_hash(root / "audit_complete.json"),
        "weights_file": "hard_negative_weights.csv", "weights_sha256": file_hash(root / "hard_negative_weights.csv"),
        "allowed_diagnoses": RULES["allowed_diagnoses"], "evidence": gate,
        "rejected_alternatives": {"geometry": "Descriptive association alone does not establish context-preserving intervention; no automatic fallback.",
            "more_siim": "The completed matched SIIM pilot failed its original gates; not repeated.",
            "frozen_heads_or_ensembles": "Earlier searches failed operating criteria; not repeated."}}
    save_json(root / "audit_decision.json", decision)
    save_json(root / "audit_status.json", {"status": "complete", "candidate_kind": decision["candidate_kind"], "updated_at": now()})
    print(json.dumps({"candidate_kind": decision["candidate_kind"], "criteria": gate["criteria"], "weighted_lesions": report["weighted_lesions"]}, indent=2), flush=True)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        parser.error("Use between one and eight image audit workers.")
    run(args.audit_root, args.workers)
