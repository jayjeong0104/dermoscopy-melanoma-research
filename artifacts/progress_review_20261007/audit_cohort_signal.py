"""Metadata-only audit: fit source priors on training, score validation only."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
MANIFEST = ROOT / "artifacts/pipeline_review_20261005/clean_melanoma_manifest.csv"
FOLDS = ROOT / "data/combined_ham_bcn_derm12345/grouped_folds.csv"
DECISIONS = ROOT / "artifacts/precision_rebuild_20261006/clean_checkpoint_decisions.csv"
SIIM = ROOT / "data/combined_ham_bcn_derm12345_siim2020/combined_manifest.csv"
SIIM_RAW = ROOT / "data/siim_isic2020/ISIC_2020_Training_GroundTruth_v2.csv"
SIIM_FOLDS = ROOT / "data/combined_ham_bcn_derm12345_siim2020/training_folds.csv"


def ranking(y, score):
    return {"n": len(y), "positive": int(np.sum(y)), "prevalence": float(np.mean(y)),
            "average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score))}


def decisions(y, predicted):
    y, predicted = np.asarray(y, dtype=bool), np.asarray(predicted, dtype=bool)
    tp, fp = int((y & predicted).sum()), int((~y & predicted).sum())
    tn, fn = int((~y & ~predicted).sum()), int((y & ~predicted).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / len(y), "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp), "precision": tp / (tp + fp) if tp + fp else None}


def training_threshold(y, score, recall=.95):
    # Highest threshold satisfying recall on training positives; no validation calibration.
    positive = np.sort(np.asarray(score)[np.asarray(y, dtype=bool)])[::-1]
    return float(positive[math.ceil(len(positive) * recall) - 1])


def wilson_interval(successes, total):
    z, p = 1.959963984540054, successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - half, center + half]


def per_source(frame):
    records = []
    for source, part in frame.groupby("source"):
        case = part.drop_duplicates("lesion_id")
        records.append({"source": source, "images": len(part), "melanoma_images": int(part.target.sum()),
                        "lesions": len(case), "melanoma_lesions": int(case.target.sum()),
                        "image_prevalence": float(part.target.mean()), "lesion_prevalence": float(case.target.mean()),
                        "known_patients": int(part.patient_id.nunique()),
                        "patient_id_present_images": int(part.patient_id.notna().sum())})
    return records


def metadata_coverage(frame):
    result = []
    for source, part in frame.groupby("source"):
        row = {"source": source, "images": len(part), "fields": {}}
        for name in ("age_approx", "sex", "anatom_site_general", "diagnosis_method", "patient_id", "image_type"):
            s = part[name]
            known = s.notna() & ~s.astype(str).str.lower().isin(["unknown", "unspecified", "nan", "none", "", "not available"])
            info = {"known": int(known.sum()), "known_fraction": float(known.mean())}
            if name == "age_approx":
                info["quantiles"] = ({str(k): float(v) for k, v in s[known].astype(float).quantile([0, .25, .5, .75, 1]).items()} if known.any() else None)
            elif name != "patient_id":
                info["counts"] = s.fillna("<missing>").astype(str).value_counts().to_dict()
            row["fields"][name] = info
        result.append(row)
    return result


def auc_decomposition(frame, probability):
    rows = []
    total_pairs = int(frame.target.sum()) * int((frame.target == 0).sum())
    for positive_source, positives in frame[frame.target == 1].groupby("source"):
        p = positives[probability].to_numpy()
        for negative_source, negatives in frame[frame.target == 0].groupby("source"):
            n = np.sort(negatives[probability].to_numpy())
            favorable = np.searchsorted(n, p, side="left") + .5 * (np.searchsorted(n, p, side="right") - np.searchsorted(n, p, side="left"))
            pairs = len(p) * len(n)
            rows.append({"positive_source": positive_source, "negative_source": negative_source,
                         "pairs": pairs, "pair_fraction": pairs / total_pairs,
                         "pair_auc": float(favorable.sum() / pairs),
                         "weighted_auc_contribution": float(favorable.sum() / total_pairs)})
    return rows


def main():
    raw = pd.read_csv(MANIFEST, low_memory=False)
    folds = pd.read_csv(FOLDS)
    merged = raw.merge(folds, on="split_group_id", validate="many_to_one")
    train, val = merged[merged.fold.isin([2, 3, 4])].copy(), merged[merged.fold == 1].copy()
    assert set(train.lesion_id).isdisjoint(val.lesion_id)
    for part in (train, val):
        assert (part.target == part.melanoma_label).all()
        assert part.groupby("lesion_id").target.nunique().max() == 1
    training_cases, validation_cases = train.drop_duplicates("lesion_id"), val.drop_duplicates("lesion_id").copy()
    result = {
        "scope": "Metadata-only source-prior study: parameters fitted on folds 2/3/4, metrics exclusively fold 1; no images decoded, no model inference, no test scoring.",
        "inputs_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [MANIFEST, FOLDS, DECISIONS, SIIM, SIIM_RAW, SIIM_FOLDS]},
        "source_distributions": {"train": per_source(train), "validation": per_source(val)},
        "diagnosis_distributions": {},
        "source_prior_baselines": {},
        "training_metadata_coverage": metadata_coverage(train),
        "training_skin_tone_ethnicity_fields": "No skin-tone/Fitzpatrick or ethnicity columns in this training manifest; performance coverage cannot be established.",
        "unit_definition": "All lesion counts refer to manifest lesion IDs. DERM12345 source_lesion_id is explicitly copied from image_id (prepare_derm12345_training.py:229-231); its one-image-per-ID counts do not establish distinct biological lesions. DERM splits use patient identity, which is the stronger available grouping. HAM/BCN use supplied lesion identities but lack patient IDs.",
        "diagnostic_confirmation_caveat": "DERM diagnosis_method is generated from malignancy (prepare_derm12345_training.py:237-239), so the field is not independently supplied proof of case-level histopathology. BCN diagnosis_method is uniformly unspecified. These fields are not used as current classifier inputs.",
    }
    for split, frame in [("train", train), ("validation", val)]:
        case = frame.drop_duplicates("lesion_id")
        result["diagnosis_distributions"][split] = case.groupby(["source", "diagnosis", "target"]).size().rename("lesions").reset_index().to_dict("records")
    for unit, fitting, evaluation in [("image", train, val), ("lesion", training_cases, validation_cases)]:
        prior = fitting.groupby("source").target.mean()
        fitted_scores, val_scores = fitting.source.map(prior), evaluation.source.map(prior)
        threshold = training_threshold(fitting.target, fitted_scores)
        per = []
        for source, part in evaluation.groupby("source"):
            per.append({"source": source, **ranking(part.target, part.source.map(prior)),
                        "all_negative": decisions(part.target, np.zeros(len(part), dtype=int))})
        result["source_prior_baselines"][unit] = {
            "training_priors": prior.to_dict(), "validation": ranking(evaluation.target, val_scores),
            "all_negative": decisions(evaluation.target, np.zeros(len(evaluation), dtype=int)),
            "fixed_half_threshold": decisions(evaluation.target, val_scores >= .5),
            "training_recall95_threshold": threshold,
            "training_calibrated_recall95_validation": decisions(evaluation.target, val_scores >= threshold),
            "within_source_validation": per,
        }
        if unit == "lesion":
            validation_cases["source_prior"] = val_scores
    model = pd.read_csv(DECISIONS)
    model = model[model.candidate == "saved_checkpoint_blend"].copy()
    assert model.lesion_id.is_unique and set(model.lesion_id) == set(validation_cases.lesion_id)
    joined = model.merge(validation_cases[["lesion_id", "source_prior"]], on="lesion_id", validate="one_to_one")
    model_auc = auc_decomposition(joined, "probability")
    prior_auc = auc_decomposition(joined, "source_prior")
    within = [r for r in model_auc if r["positive_source"] == r["negative_source"]]
    result["existing_clean_model_validation_comparison"] = {
        "candidate": "saved_checkpoint_blend", "ranking": ranking(joined.target, joined.probability),
        "existing_crossfit_decisions": decisions(joined.target, joined.prediction),
        "score_spearman_with_training_source_prior": float(spearmanr(joined.probability, joined.source_prior).statistic),
        "within_source": [{"source": source, **ranking(part.target, part.probability)} for source, part in joined.groupby("source")],
        "source_prior_pair_auc": prior_auc, "model_pair_auc": model_auc,
        "within_source_pair_weighted_model_auc": sum(r["weighted_auc_contribution"] for r in within) / sum(r["pair_fraction"] for r in within),
        "within_source_pair_fraction": sum(r["pair_fraction"] for r in within),
        "interpretation": "Source priors demonstrate label-source association; their AP/AUC does not causally quantify what the neural network learned. Within-source ranking must be reported to avoid rewarding only dataset separation."
    }
    multi = []
    for (source, target), part in train.groupby(["source", "target"]):
        size = part.groupby("lesion_id").size()
        patients = part.dropna(subset=["patient_id"]).groupby("patient_id").size()
        multi.append({"source": source, "melanoma_target": int(target), "images": len(part), "lesions": len(size),
                      "lesions_with_multiple_images": int((size > 1).sum()), "multiimage_lesion_fraction": float((size > 1).mean()),
                      "images_per_lesion_mean": float(size.mean()), "images_per_lesion_max": int(size.max()),
                      "known_patients": len(patients), "images_per_known_patient_max": int(patients.max()) if len(patients) else None,
                      "effective_patients_under_image_weighting": float(patients.sum() ** 2 / (patients ** 2).sum()) if len(patients) else None})
    result["training_case_diversity"] = multi
    val_sizes = val.groupby("lesion_id").size()
    result["validation_multi_view"] = {"images": len(val), "lesions": len(val_sizes), "multiple_image_lesions": int((val_sizes > 1).sum()),
                                     "fraction_lesions_with_multiple_images": float((val_sizes > 1).mean()),
                                     "interpretation": "Saved validation predictions average available photographs per lesion. This is not a demonstrated single-photograph workflow; repeated images also need not be independent viewpoints."}
    negatives_high_risk = validation_cases[(validation_cases.target == 0) & (validation_cases.high_risk_label == 1)]
    result["task_semantics"] = {"target": "Melanoma versus non-melanoma dermoscopic lesion classification, not all skin cancer detection.",
                                "validation_nonmelanoma_highrisk_lesions": len(negatives_high_risk),
                                "validation_negative_highrisk_diagnoses": negatives_high_risk.diagnosis.value_counts().to_dict(),
                                "image_domain": "Training sources are dermoscopic lesion collections; this audit supplies no evidence of performance on ordinary consumer photographs or population screening."}
    n, positives = len(validation_cases), int(validation_cases.target.sum())
    negatives = n - positives
    allowed_errors = math.floor(.05 * n)
    allowed_fn = math.floor(.05 * positives)
    max_fp = allowed_errors - allowed_fn
    result["accuracy95_sensitivity95_math"] = {
        "validation_lesions": n, "positive_lesions": positives, "negative_lesions": negatives,
        "all_negative_accuracy": negatives / n,
        "allowed_errors_for_accuracy95": allowed_errors, "allowed_false_negatives_for_sensitivity95": allowed_fn,
        "at_largest_allowed_fn_max_false_positives": max_fp,
        "at_largest_allowed_fn_required_specificity": 1 - max_fp / negatives,
        "at_largest_allowed_fn_minimum_precision": (positives - allowed_fn) / (positives - allowed_fn + max_fp),
        "current_model_false_positives": int(((joined.target == 0) & (joined.prediction == 1)).sum()),
        "current_model_false_negatives": int(((joined.target == 1) & (joined.prediction == 0)).sum()),
        "nominal_independent_case_sensitivity95_point_estimate_interval": wilson_interval(positives - allowed_fn, positives),
        "true_positives_needed_for_nominal_wilson_lower_bound95": next(tp for tp in range(positives + 1) if wilson_interval(tp, positives)[0] >= .95),
        "interval_caveat": "Illustrative 95% Wilson interval assumes independent Bernoulli cases; actual grouping and development selection violate a simple independent-trial interpretation. A 95% point estimate is not a 95% lower confidence bound.",
        "interpretation": "Joint 95% accuracy and 95% sensitivity is mathematically testable on a defined cohort, but cannot be promised from these results. Ordinary accuracy alone mostly rewards the negative majority. Validation is development data and cannot establish a new independent final claim."
    }
    ext = pd.read_csv(SIIM, low_memory=False)
    siim = ext[ext.source == "SIIM_ISIC_2020"].copy()
    official = pd.read_csv(SIIM_RAW)
    siim_y = siim.melanoma_target.astype(int)
    siim_patient = siim.groupby("patient_id").melanoma_target.max()
    siim_cases = siim.drop_duplicates("lesion_id")
    external_folds = pd.read_csv(SIIM_FOLDS)
    siim_with_folds = siim.merge(external_folds, on="split_group_id", validate="many_to_one")
    patient_counts = siim.groupby("patient_id").size()
    result["available_additional_training_signal"] = {
        "SIIM_ISIC_2020": {
            "already_local": True, "retained_images": len(siim), "retained_lesions": len(siim_cases),
            "retained_melanoma_images": int(siim_y.sum()), "retained_melanoma_lesions": int(siim_cases.melanoma_target.sum()),
            "patients": len(siim_patient), "melanoma_patient_groups": int(siim_patient.sum()),
            "melanoma_prevalence_images": float(siim_y.mean()),
            "source_hash_overlap_current_clean_cohort": len(set(siim.sha256) & set(raw.sha256)),
            "image_id_overlap_current_clean_cohort": len(set(siim.image_id) & set(raw.image_id)),
            "existing_assigned_folds": siim_with_folds.fold.value_counts().sort_index().to_dict(),
            "official_diagnosis_counts": official.diagnosis.value_counts().to_dict(),
            "binary_only_retained_images": int((siim.diagnosis_label_available == 0).sum()),
            "images_per_patient_median": float(patient_counts.median()), "images_per_patient_max": int(patient_counts.max()),
            "effective_patients_under_image_weighting": float(patient_counts.sum() ** 2 / (patient_counts ** 2).sum()),
            "interpretation": "Existing SHA metadata identifies additional images and patient groups without downloading. Zero exact-hash/ID overlap does not rule out transformed duplicates or cross-dataset identity aliases. Low melanoma prevalence and predominantly untyped negatives can strengthen source shortcuts if blindly pooled. Treat as a separate source-controlled experiment with patient grouping and masked unknown diagnosis supervision, not a guaranteed accuracy gain."
        },
        "existing_external_cohorts": "DERM12345/test, PH2Dataset, and data/hiba_external are evaluation-designated cohorts; do not silently turn them into training data. HIBA supplies skin-tone and patient metadata but is not part of the current training cohort.",
        "ISIC2019": "Not rescanned here; prior review already demonstrated substantial renamed-image overlap.",
        "scope_limit": "No new source search, download, large image scan, relabeling, fold mutation, or model experiment."
    }
    base_fold_check = folds.merge(external_folds, on="split_group_id", validate="one_to_one", suffixes=("_base", "_extended"))
    assert len(base_fold_check) == len(folds) and (base_fold_check.fold_base == base_fold_check.fold_extended).all()
    assert set(siim_with_folds.fold) == {2, 3, 4}
    assert siim_with_folds.groupby("patient_id").fold.nunique().max() == 1
    assert siim_with_folds.groupby("lesion_id").patient_id.nunique().max() == 1
    positive = siim_with_folds[siim_with_folds.melanoma_target == 1]
    negative = siim_with_folds[siim_with_folds.melanoma_target == 0]
    official_check = siim[["image_id", "melanoma_target"]].merge(official[["image_name", "target", "diagnosis"]], left_on="image_id", right_on="image_name", validate="one_to_one")
    assert len(official_check) == len(siim)
    assert (official_check.melanoma_target == official_check.target).all()
    assert (official_check.target == official_check.diagnosis.eq("melanoma").astype(int)).all()
    positive_patients = positive.groupby("patient_id").size()
    fold_counts = []
    for fold, part in siim_with_folds.groupby("fold"):
        pos, neg = part[part.melanoma_target == 1], part[part.melanoma_target == 0]
        fold_counts.append({"fold": int(fold), "images": len(part), "patients": int(part.patient_id.nunique()),
                            "positive_images": len(pos), "positive_lesion_ids": int(pos.lesion_id.nunique()),
                            "positive_patients": int(pos.patient_id.nunique()),
                            "typed_negatives": int(neg.diagnosis_label_available.sum()),
                            "binary_only_negatives": int((neg.diagnosis_label_available == 0).sum())})
    dimensions = siim.groupby(["width", "height"]).agg(images=("image_id", "size"), positives=("melanoma_target", "sum")).sort_values("images", ascending=False).head(12).reset_index()
    dimensions["melanoma_prevalence"] = dimensions.positives / dimensions.images
    duplicates = pd.read_csv(ROOT / "data/combined_ham_bcn_derm12345_siim2020/exact_duplicates.csv", low_memory=False)
    duplicate_sources = duplicates.groupby("sha256").source.nunique()
    paired_negatives = negative[negative.patient_id.isin(positive.patient_id)]
    siim_review = {
        "scope": "Metadata and cached-hash audit only; no data changes, decoding, inference or new partitioning.",
        "inputs_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [MANIFEST, FOLDS, SIIM, SIIM_RAW, SIIM_FOLDS]},
        "existing_training_folds": fold_counts,
        "independence": {
            "positive_image_and_lesion_ids": len(positive), "positive_named_patient_groups": len(positive_patients),
            "positive_ids_per_patient_distribution": positive_patients.value_counts().sort_index().to_dict(),
            "effective_positive_patients_under_image_weighting": float(positive_patients.sum() ** 2 / (positive_patients ** 2).sum()),
            "positive_patients_with_negative_controls": len(set(positive.patient_id) & set(negative.patient_id)),
            "negative_controls_from_positive_patients": len(paired_negatives),
            "typed_negative_controls_from_positive_patients": int(paired_negatives.diagnosis_label_available.sum()),
            "current_base_training_positive_manifest_ids": int(training_cases.target.sum()),
            "potential_positive_manifest_id_increase_fraction": len(positive) / int(training_cases.target.sum()),
            "current_base_positive_patient_identity_limit": "DERM has 43 named positive patient groups; HAM/BCN positive patient counts are unavailable. DERM lesion IDs are image proxies. Therefore 874 base positive IDs plus 581 SIIM IDs must not be described as 1455 independent patients or proven biological lesions.",
            "cross_source_identity_limit": "SIIM patient IDs are prefixed by source. The metadata does not establish globally linked patient identities against HAM/BCN/DERM; zero image overlap cannot prove disjoint real people."
        },
        "exact_duplicate_evidence": {
            "retained_siim_hash_overlap_with_entire_base": len(set(siim.sha256) & set(raw.sha256)),
            "retained_siim_image_id_overlap_with_entire_base": len(set(siim.image_id) & set(raw.image_id)),
            "existing_duplicate_rows": len(duplicates), "duplicate_groups": int(duplicates.sha256.nunique()),
            "duplicate_rows_sources": duplicates.source.value_counts().to_dict(),
            "cross_source_duplicate_groups_in_existing_audit": int((duplicate_sources > 1).sum()),
            "removed_positive_photos": int(official.target.sum() - len(positive)),
            "limit": "Previously computed byte hashes only; no new near-duplicate or patient-alias proof."
        },
        "label_quality": {
            "retained_rows_checked_against_official_binary_labels": len(official_check),
            "official_binary_label_mismatches": int((official_check.melanoma_target != official_check.target).sum()),
            "retained_supervised_melanoma": len(positive), "retained_supervised_nevus": int((siim.diagnosis == "NV").sum()),
            "retained_supervised_benign_keratosis": int((siim.diagnosis == "BKL").sum()),
            "retained_binary_only_negative": int((siim.diagnosis_label_available == 0).sum()),
            "interpretation": "Binary-only negatives have an official non-melanoma target; they are not unlabeled for the binary task. Their fine diagnosis is unknown/unrepresentable and must retain zero diagnosis-head supervision. Current prepared rows agree with official melanoma diagnosis/target semantics; the older combined base still needs the clean corrected labels rather than wholesale reuse.",
            "provenance": "Local official ISIC_2020_Training_GroundTruth_v2.csv supplies patient_id, lesion_id, diagnosis, benign_malignant and target. prepare_siim_isic2020.py checks target against melanoma diagnosis and merges official exact duplicates. diagnosis_method='histopathology' is generated by preparation for positives, not an independent original per-case confirmation field in this CSV."
        },
        "available_metadata": {
            "original_columns": official.columns.tolist(),
            "retained_missing_fields": {name: int(siim[name].isna().sum()) for name in ["age_approx", "sex", "anatom_site_general", "patient_id", "source_lesion_id", "capture_date"]},
            "positive_missing_fields": {name: int(positive[name].isna().sum()) for name in ["age_approx", "sex", "anatom_site_general"]},
            "positive_sex_counts": positive.sex.value_counts().to_dict(),
            "positive_age_quantiles": {str(k): float(v) for k, v in positive.age_approx.quantile([0, .25, .5, .75, 1]).items()},
            "not_available": ["acquisition institution/camera IDs", "follow-up duration and visits", "capture dates", "case-level original diagnostic verification method", "skin tone/ethnicity"],
            "interpretation": "Patient and lesion identifiers are sufficient for a patient-grouped development experiment within SIIM; age/sex/anatomic site permit measured matching or stratified auditing. These fields do not establish prospective follow-up quality, site independence, or population representativeness."
        },
        "technical_distribution": {
            "top_resolution_groups": dimensions.to_dict("records"),
            "all_image_width_median": float(siim.width.median()), "positive_width_median": float(positive.width.median()),
            "all_image_height_median": float(siim.height.median()), "positive_height_median": float(positive.height.median()),
            "interpretation": "Resolution is strongly associated with the label inside SIIM (6000x4000: 21/14277 positive; 2592x1936: 71/674). Resizing standardizes tensor dimensions but may retain source/acquisition appearance. Positive-only additions make dataset membership perfectly predictive and are inappropriate for a controlled morphology-learning experiment."
        },
        "partition_guards": {
            "existing_base_groups_checked": len(base_fold_check), "base_fold_changes": 0,
            "siim_in_validation_or_test": int(siim_with_folds.fold.isin([0, 1]).sum()),
            "max_folds_per_siim_patient": int(siim_with_folds.groupby("patient_id").fold.nunique().max()),
            "requirement": "Retain base validation fold1 and test fold0 unchanged. Only existing SIIM folds2/3/4 may enter this training addition. Do not call a generic new five-fold partition on the combined cohort or create SIIM val/test folds to report as new independent evidence. Any future inner development fold must be grouped by SIIM patient."
        },
        "recommended_controlled_experiment": {
            "candidate": "Construct a separate derived artifact from the corrected clean base plus eligible SIIM training rows, with explicit melanoma targets and unknown diagnosis masks; preserve all existing image/lesion/patient identity and base holdouts.",
            "sampling": "Predeclare per-source/target and patient exposure, and include SIIM negative controls. Avoid either a positive-only SIIM arm or allowing 26700 binary-only negatives to overwhelm the existing negative distribution. Keep source and resolution-group exposure reports so changed camera composition is visible.",
            "measurement": "Compare to the frozen no-SIIM recipe using the same base validation protocol and within-source high-sensitivity false positives. This measures transfer to the existing development cohort, not prospective clinical efficacy or SIIM generalization.",
            "decision": "The available metadata supports a bounded patient-grouped positive-diversity development experiment. It cannot prove globally independent patients, verified follow-up or a new clinical acceptance result."
        }
    }
    (OUTPUT / "siim_training_diversity_review.json").write_text(json.dumps(siim_review, indent=2, allow_nan=False) + "\n")
    result["recommended_actions"] = [
        {"priority": 1, "action": "Define and freeze the target as melanoma triage on dermoscopic lesions, with sensitivity and false-positive rate/precision at a specified unit and prevalence. A broad skin-cancer goal requires a separate target and acceptance protocol, because current negatives include BCC/SCC/AK.", "evidence": "Current clean melanoma targets and 511 nonmelanoma high-risk validation cases."},
        {"priority": 2, "action": "Finish the already-planned natural-lesion comparison and report both pooled and within-source validation performance, with NV/BKL false positives. Do not treat source-only ranking as evidence that the model has learned no lesion signal.", "evidence": "Source-only AUROC .666 versus model .914; model within-source AUROC .848/.957/.878."},
        {"priority": 3, "action": "Test the actual intended one-photo workflow separately from multi-image lesion averaging before describing its accuracy. Retain patient grouping and state image-level proxy limits for DERM.", "evidence": "24.13% of validation IDs have multiple photos; 94.29% of training BCN melanoma lesions have multiple photos, averaging 5.43."},
        {"priority": 4, "action": "For the next data intervention, prefer a controlled addition of already-local SIIM training rows to the corrected clean base in a new derived manifest, with existing patient-only training folds, explicit melanoma targets, unknown diagnosis masks and source controls. Do not wholesale reuse the legacy combined manifest. Compare against the frozen reference on the same development cohort before claiming benefit.", "evidence": "32693 locally indexed images, 581 melanoma IDs and 428 melanoma patient groups absent from current clean image IDs and exact hashes. Most added images are binary-only negatives and prevalence is only 1.78%."},
        {"priority": 5, "action": "Reserve independent cases and patient/demographic coverage for the eventual acceptance test. Repeated use of existing validation or external cohorts cannot produce an independent new claim; do not silently convert them into training.", "evidence": "Training lacks patient IDs for HAM/BCN and all training skin-tone/ethnicity fields; DERM has no age/sex/site metadata."}
    ]
    joined.to_csv(OUTPUT / "validation_source_prior_comparison.csv", index=False)
    (OUTPUT / "cohort_signal_review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ["source_prior_baselines", "existing_clean_model_validation_comparison", "accuracy95_sensitivity95_math", "task_semantics", "available_additional_training_signal"]}, indent=2))


if __name__ == "__main__":
    main()
