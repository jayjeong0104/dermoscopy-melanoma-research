"""Independent verification of the bounded fixed auxiliary-weight BCN experiment.

No producer audit/trainer/evaluator is imported. Original image bytes and gradient
execution are deliberately excluded; saved gradient arithmetic is reconstructed.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from verify_bcn_border_study import BCNBorderVerifier, plan_fingerprint, bcn_gate
from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, IDENTITY,
    read, local, instant, recompute_allocation)
from verify_positive_tail_study_postrun import selection_gate

DEFAULT = ROOT / "artifacts/bcn_aux_weight_20261106"
AUDIT_ROOT = ROOT / "artifacts/bcn_remaining_20261106"
REJECTED_PROPOSAL = ROOT / "artifacts/bcn_binary_20261106/proposal_decision.json"
AUX_FIELDS = set()  # Original trainer: no added run configuration fields.
PATH_FIELDS = {"manifest", "fold_assignments", "output_root", "sampling_policy_file",
    "sampling_policy_file_sha256", "resume_run_dir"}


def matched_configs(control, candidate):
    """Only the scalar loss ablation and its explicit provenance may differ."""
    omitted = PATH_FIELDS | {"diagnosis_loss_weight"}
    return (control.get("diagnosis_loss_weight") == .25
        and candidate.get("diagnosis_loss_weight") == .5
        and {k: v for k, v in control.items() if k not in omitted}
        == {k: v for k, v in candidate.items() if k not in omitted})


def allowed_audit_input(path):
    """Only fitting evidence and the exact untrained-proposal decision record."""
    path = Path(path).resolve()
    return (path.is_relative_to(AUDIT_ROOT.resolve()) or path.is_relative_to((ORIGIN / "audit").resolve())
        or path == REJECTED_PROPOSAL.resolve())


def independent_view_counts(images, lesions):
    """Reconstruct lesion logits and per-view calls without producer aggregation."""
    thresholds = {(r.source, r.lesion_id): float(r.audit_threshold) for r in lesions.itertuples()}
    groups = defaultdict(list)
    for row in images.itertuples():
        score = float(row.direct_probability)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid image probability")
        groups[(row.source, row.lesion_id)].append(score)
    if set(groups) != set(thresholds):
        raise ValueError("OOF lesion/image coverage differs")
    result = {}
    for key, values in groups.items():
        clipped = [max(1e-6, min(1-1e-6, v)) for v in values]
        logit = math.fsum(math.log(v/(1-v)) for v in clipped) / len(values)
        result[key] = {"direct_probability": 1/(1+math.exp(-logit)),
            "nviews": len(values), "positive_views": sum(v >= thresholds[key] for v in values)}
    return result


def counts_for(rows, views):
    """Counts used in the cause claim, all relative to fixed historical thresholds."""
    stats = [views[(r.source, r.lesion_id)] for r in rows.itertuples()]
    return {"n": len(rows), "positive": int(rows.target.sum()),
        "FP": int(((rows.target == 0) & (rows.prediction == 1)).sum()),
        "FN": int(((rows.target == 1) & (rows.prediction == 0)).sum()),
        "multiview": sum(r["nviews"] > 1 for r in stats),
        "mixed_view_predictions": sum(0 < r["positive_views"] < r["nviews"] for r in stats),
        "majority_positive": sum(2*r["positive_views"] >= r["nviews"] for r in stats),
        "all_views_positive": sum(r["positive_views"] == r["nviews"] for r in stats)}


def independent_gradient_sample(audited, images):
    """Fixed fold/diagnosis/outcome caps, then score-independent photo choice."""
    chosen = []; support = []
    def rank(*values):
        return hashlib.sha256("|".join(map(str, values)).encode()).hexdigest()
    for fold in (0, 1):
        for diagnosis in ("AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"):
            for stratum in (("MEL",) if diagnosis == "MEL" else ("FP", "TN")):
                part = audited.loc[audited.source.eq("BCN20000") & audited.oof_fold.eq(fold) & audited.diagnosis.eq(diagnosis)]
                if stratum != "MEL":
                    part = part.loc[part.false_positive.eq(stratum == "FP")]
                order = sorted(part.itertuples(), key=lambda r: rank(20261106, fold, diagnosis, stratum, r.lesion_id))
                selected = order[:32 if stratum == "MEL" else 8]
                support.append({"fold": fold, "diagnosis": diagnosis, "stratum": stratum,
                    "available_lesions": len(order), "selected_lesions": len(selected)})
                for lesion in selected:
                    photos = images.loc[images.source.eq(lesion.source) & images.lesion_id.eq(lesion.lesion_id)]
                    image = min(photos.itertuples(), key=lambda r: rank(r.sha256, r.image_id))
                    row = {key: getattr(image, key) for key in ("source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis", "diagnosis_label_available", "sha256", "image_path", "oof_fold")}
                    row.update(stratum=stratum, lesion_direct_probability=lesion.direct_probability,
                        lesion_audit_threshold=lesion.audit_threshold)
                    chosen.append(row)
    return pd.DataFrame(chosen), support


def gradient_summary(rows, key):
    valid = [row[key] for row in rows if row[key]["valid"]]
    return {"count": len(rows), "valid_count": len(valid),
        **{f"{aggregation}_{field}": (float(np.mean([r[field] for r in valid])) if aggregation == "mean" else float(np.median([r[field] for r in valid]))) if valid else None
            for field in ("cosine", "q") for aggregation in ("mean", "median")},
        "conflict_fraction": sum(r["conflict"] for r in valid)/len(valid) if valid else None,
        "reversal_fraction": sum(r["reversal"] for r in valid)/len(valid) if valid else None}


def gradient_gate(groups):
    rows = [r for r in groups if r["stratum"] == "FP" and r["diagnosis"] == "ALL"]
    return (len(rows) == 2 and {r["fold"] for r in rows} == {0, 1}
        and all(r["feature"]["mean_q"] is not None and r["feature"]["mean_q"] < 0
            and r["feature"]["conflict_fraction"] > .5 for r in rows))


def gradient_scalar_consistent(value):
    b, a = value["binary_norm"], value["weighted_aux_norm"]
    if not all(math.isfinite(v) and v >= 0 for v in (b, a)):
        return False
    if not value["valid"]:
        return min(b*b, a*a) <= 1e-24 and all(value[k] is None for k in ("cosine", "q", "conflict", "reversal"))
    q, cosine = value["q"], value["cosine"]
    return (min(b*b, a*a) > 1e-24 and math.isfinite(q) and math.isfinite(cosine)
        and abs(cosine) <= 1+1e-10 and math.isclose(q, cosine*a/b, rel_tol=1e-9, abs_tol=1e-10)
        and value["conflict"] == (q < 0) and value["reversal"] == (q < -1))


def auxiliary_increase_alignment(groups, images):
    """Descriptive support for one post-audit hypothesis, never a removal-gate override."""
    fp = [r for r in groups if r["stratum"] == "FP" and r["diagnosis"] == "ALL"]
    melanoma = [r for r in images if r["stratum"] == "MEL"]
    return (len(fp) == 2 and {r["fold"] for r in fp} == {0, 1}
        and all(r[key]["mean_q"] is not None and r[key]["mean_q"] > 0
            for r in fp for key in ("feature", "projection_parameters"))
        and len(melanoma) == 64 and {r["fold"] for r in melanoma} == {0, 1}
        and all(r[key]["valid"] and r[key]["q"] > 0
            for r in melanoma for key in ("feature", "projection_parameters")))


class BCNAuxWeightVerifier(BCNBorderVerifier):
    def __init__(self, output=DEFAULT):
        super().__init__(output)

    def auxiliary_recipe(self, value, arm):
        self.check(not any(k.startswith(("border_", "auxiliary_")) for k in value),
            "Auxiliary-weight experiment must use unchanged original trainer fields.")
        self.check(value.get("diagnosis_loss_weight") == (.25 if arm == "control" else .5),
            "Fixed auxiliary loss weight differs.")

    def image_aggregation(self, directory, manifest, selected_sha, role):
        # Inference must use the unchanged direct-head recipe, never a border adapter.
        result = SourceVerifier.image_aggregation(self, directory, manifest, selected_sha, role)
        plan = read(directory / "inference_plan.json")
        self.check(not any(k.startswith("border_") for k in plan),
            "Binary inference unexpectedly changed preprocessing.")
        self.digest(directory / "inference_plan.json")
        return result

    def remaining_audit(self, fitting):
        directory = AUDIT_ROOT / "audit"
        path = directory / "remaining_oof_audit.json"
        report = read(path); self.digest(path)
        original = ORIGIN / "audit"
        marker = read(original / "audit_complete.json")
        self.binding(original / "audit_complete.json", report["audit_complete_sha256"],
            "Original fitting audit completion changed.")
        self.binding(directory / "audit_remaining.py", report["code_sha256"],
            "Remaining-error audit producer changed.")
        expected_names = {"fit_manifest.csv", "oof_image_predictions.csv", "oof_predictions.csv", "audited_lesions.csv"}
        self.check(set(report["inputs_sha256"]) == expected_names,
            "Remaining-error audit exceeded fitting-only inputs.")
        historical = {**marker["input_sha256"], **marker["outputs_sha256"]}
        for name, sha in report["inputs_sha256"].items():
            self.check(historical.get(name) == sha, "Remaining-error audit changed historical inputs.")
            self.binding(original / name, sha, "Remaining-error audit input changed.")
        fit = pd.read_csv(original / "fit_manifest.csv", low_memory=False)
        images = pd.read_csv(original / "oof_image_predictions.csv")
        lesions = pd.read_csv(original / "oof_predictions.csv")
        audited = pd.read_csv(original / "audited_lesions.csv")
        self.same_rows(fit, fitting, IDENTITY, "Remaining audit fitting identity.", ["source", "image_id"])
        self.same_rows(images, fit, IDENTITY, "Remaining audit image identity.", ["source", "image_id"])
        self.check(fit.study_role.eq("fit").all() and fit.original_fold.isin([2, 3, 4]).all()
            and images.study_role.eq("audit_oof").all() and lesions.study_role.eq("audit_oof").all(),
            "Remaining audit uses non-fitting roles.")
        keys = ["source", "lesion_id"]
        self.check(not images.duplicated(["source", "image_id"]).any() and not lesions.duplicated(keys).any(),
            "Duplicated fitting OOF identities.")
        self.check(lesions.groupby(["source", "split_group_id"]).oof_fold.nunique().eq(1).all(),
            "Known fitting group crosses OOF folds.")
        self.check((lesions.target.eq(1) == lesions.diagnosis.eq("MEL")).all(),
            "OOF explicit binary labels conflict with melanoma diagnosis.")
        views = independent_view_counts(images, lesions)
        for row in lesions.itertuples():
            self.check(math.isclose(row.direct_probability, views[(row.source, row.lesion_id)]["direct_probability"], abs_tol=3e-7),
                "Remaining audit changed canonical direct aggregation.")
        joined = lesions.merge(audited[keys + ["high_border_dark"]], on=keys, validate="one_to_one")
        self.check(len(joined) == len(lesions), "Remaining audit border coverage differs.")
        bcn = joined.loc[joined.source.eq("BCN20000")]
        fp = bcn.loc[bcn.target.eq(0) & bcn.prediction.eq(1)]
        other = fp.loc[~fp.high_border_dark]
        self.compare(fp.diagnosis.value_counts().to_dict(), report["BCN_FP_diagnosis_counts"],
            "Remaining BCN FP diagnosis counts.")
        self.compare(other.diagnosis.value_counts().to_dict(), report["BCN_nonheavy_FP_diagnosis_counts"],
            "Remaining nonheavy BCN FP diagnosis counts.")
        self.compare(counts_for(fp, views), report["BCN_FP_multiview_summary"],
            "Independent BCN false-positive repeated-view counts.")
        self.compare(counts_for(other, views), report["BCN_nonheavy_FP_multiview_summary"],
            "Independent nonheavy BCN repeated-view counts.")
        # Reconstruct diagnosis head agreement separately from the binary labels.
        columns = [c for c in lesions if c.startswith("diagnosis_probability_")]
        lesions["diagnosis_argmax"] = lesions[columns].idxmax(axis=1).str.removeprefix("diagnosis_probability_")
        for saved in report["cross_head"]:
            part = lesions.loc[lesions.source.eq(saved["source"]) & lesions.oof_fold.eq(saved["fold"])]
            negative = part.loc[part.target.eq(0) & part.prediction.eq(1)]
            logits = [np.log(np.clip(part[c].to_numpy(), 1e-6, 1-1e-6) / (1-np.clip(part[c].to_numpy(), 1e-6, 1-1e-6)))
                for c in ("direct_probability", "diagnosis_probability_MEL")]
            self.compare({"FP": len(negative), "FP_aux_argmax_MEL": int(negative.diagnosis_argmax.eq("MEL").sum()),
                "FP_aux_correct": int(negative.diagnosis_argmax.eq(negative.diagnosis).sum()),
                "correlation_binary_diagnosis_logits": float(np.corrcoef(*logits)[0, 1])}, saved,
                "Independent auxiliary/binary head agreement.")
        saved = pd.read_csv(directory / "remaining_oof_lesions.csv")
        self.digest(directory / "remaining_oof_lesions.csv")
        self.same_rows(saved, joined, [*keys, "target", "diagnosis", "direct_probability", "high_border_dark"],
            "Remaining audit lesion output identity.", keys)
        for row in saved.itertuples():
            expected = views[(row.source, row.lesion_id)]
            self.check(row.nviews == expected["nviews"] and row.positive_views == expected["positive_views"],
                "Saved repeated-view counts changed.")
        return {"BCN_false_positives": len(fp), "outside_heavy_border": len(other),
            "all_views_positive": counts_for(fp, views)["all_views_positive"],
            "training_only": True, "gradient_conflict_inferred_from_scores": False}

    def border_audit(self, fitting):
        # Inherited runner calls this audit hook; no border treatment is used.
        remaining = self.remaining_audit(fitting)
        gradient = self.gradient_audit(fitting)
        combined = read(self.output / "audit/audit.json")
        self.marker(self.output / "audit/audit_complete.json")
        self.digest(self.output / "audit/audit.json")
        expected_references = {
            "remaining_audit": AUDIT_ROOT / "audit/remaining_oof_audit.json",
            "gradient_audit": AUDIT_ROOT / "gradient_audit/gradient_results.json",
            "gradient_plan": AUDIT_ROOT / "gradient_audit/audit_plan.json",
            "gradient_marker": AUDIT_ROOT / "gradient_audit/audit_complete.json",
        }
        for key, expected_path in expected_references.items():
            self.check(local(combined[key + "_path"]) == expected_path.resolve(), "Combined audit source path changed.")
            self.binding(expected_path, combined[key + "_sha256"], "Combined audit source changed.")
        self.check(local(combined["rejected_proposal_record_path"]) == REJECTED_PROPOSAL.resolve(),
            "Rejected auxiliary-removal proposal record path changed.")
        self.binding(REJECTED_PROPOSAL, combined["rejected_proposal_record_sha256"],
            "Rejected auxiliary-removal proposal record changed.")
        rejected = read(REJECTED_PROPOSAL)
        self.check(rejected["proposal"] == "zero_auxiliary_loss_v1" and rejected["diagnosis_loss_weight"] == 0
            and rejected["decision"] == "rejected_before_training" and rejected["training_runs"] == 0
            and rejected["original_gradient_gate_passed"] is False and rejected["new_outer_inference"] is False
            and rejected["evaluation_rules_relaxed"] is False,
            "Untrained auxiliary-removal rejection was misrepresented.")
        self.check(local(rejected["gradient_results_path"]) == expected_references["gradient_audit"].resolve(),
            "Rejected proposal used different diagnostic evidence.")
        self.binding(expected_references["gradient_audit"], rejected["gradient_results_sha256"],
            "Rejected proposal gradient evidence changed.")
        self.check(not list(REJECTED_PROPOSAL.parent.glob("seed_*/*/training/run_*")),
            "Rejected zero-auxiliary proposal unexpectedly trained.")
        for name, sha in combined["inputs_sha256"].items():
            path = local(name)
            self.check(allowed_audit_input(path),
                "Combined audit input escaped fitting-only evidence.")
            self.binding(path, sha, "Combined audit input changed.")
        self.check(combined.get("training_only") is True and combined.get("scored_or_calibration_data_used") is False,
            "Binary experiment audit scope differs.")
        self.check("candidate_evidence_gate_passed" not in combined
            and combined.get("original_auxiliary_removal_gate_passed") is False
            and combined.get("intervention_selected_after_fitting_audit") is True
            and combined.get("candidate_justification") == "post_audit_local_alignment"
            and combined.get("auxiliary_treatment") == "double_auxiliary_loss_v1",
            "Auxiliary-weight hypothesis misrepresents post-audit selection or failed removal gate.")
        self.check(instant(combined["completed_at_utc"]) >= instant(gradient["completed_at_utc"]),
            "Combined audit predates its supporting gradient diagnostic.")
        frame, _, allocations, masses = recompute_allocation(fitting)
        return ({"completed_at_utc": combined["completed_at_utc"], "training_only": True,
            "scored_or_calibration_data_used": False, "remaining_error_audit": remaining,
            "gradient_audit": gradient, "gradient_execution_replayed": False},
            frame, allocations["control"], {"control": masses["control"], "candidate": masses["control"]})

    def gradient_audit(self, fitting):
        directory = AUDIT_ROOT / "gradient_audit"
        plan = read(directory / "audit_plan.json")
        report = read(directory / "gradient_results.json")
        self.marker(directory / "audit_complete.json")
        marker = read(directory / "audit_complete.json")
        self.check(marker.get("status") == "complete" and marker.get("training_only") is True
            and marker.get("scored_or_calibration_data_used") is False and marker.get("optimizer_steps") == 0,
            "Gradient completion scope differs.")
        self.check(marker["inputs_sha256"] == plan["input_sha256"], "Gradient completion input bindings differ.")
        self.check(set(marker["outputs_sha256"]) == {"audit_plan.json", "sample.csv", "gradient_results.json"},
            "Gradient completion omitted declared outputs.")
        self.check(set(marker["code_sha256"]) == {"bcn_remaining_aux_audit.py", "test_bcn_remaining_aux_audit.py", "complete_bcn_aux_audit.py"},
            "Gradient completion code bindings differ.")
        for name, sha in marker["code_sha256"].items():
            self.binding(ROOT / name, sha, "Gradient completion checked source changed.")
        self.binding(directory / "audit_plan.json", report["plan_sha256"], "Gradient audit plan changed.")
        self.binding(directory / "sample.csv", plan["sample_sha256"], "Gradient audit sample changed.")
        self.check(report["sample_sha256"] == plan["sample_sha256"], "Gradient sample/report binding differs.")
        self.binding(ROOT / "bcn_remaining_aux_audit.py", plan["audit_code_sha256"], "Gradient diagnostic code changed.")
        self.check(report["code_sha256"] == plan["audit_code_sha256"], "Gradient diagnostic source/report binding differs.")
        self.check(plan["training_only"] is True and plan["new_training"] is False and plan["no_outer_data"] is True
            and report["training_only"] is True and report["optimizer_steps"] == 0 and report["status"] == "complete",
            "Gradient diagnostic scope or optimizer updates changed.")
        self.check(instant(plan["prepared_at"]) < instant(report["completed_at"]), "Gradient diagnostic plan followed completion.")
        for name, sha in plan["input_sha256"].items():
            path = local(name)
            self.check(path.is_relative_to((ORIGIN / "audit").resolve()), "Gradient diagnostic input escapes original fitting audit.")
            self.binding(path, sha, "Gradient diagnostic input changed.")
        original = ORIGIN / "audit"
        audited = pd.read_csv(original / "audited_lesions.csv")
        images = pd.read_csv(original / "oof_image_predictions.csv")
        expected, support = independent_gradient_sample(audited, images)
        sample = pd.read_csv(directory / "sample.csv")
        self.check(0 < len(sample) == plan["sample_count"] == report["images"] <= 288 and not sample.lesion_id.duplicated().any(),
            "Gradient sample count or independence unit changed.")
        self.same_rows(sample, expected, list(expected.columns), "Independent gradient sample selection.", ["source", "image_id"])
        self.check(sample.image_id.tolist() == expected.image_id.tolist(), "Gradient fixed sample order changed.")
        self.compare(support, plan["stratum_support"], "Gradient sampling-stratum support differs.")
        self.check(set(sample.source) == {"BCN20000"} and sample.diagnosis_label_available.eq(1).all()
            and (sample.target.eq(1) == sample.diagnosis.eq("MEL")).all(), "Gradient sample source or labels changed.")
        fields = ["source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis", "sha256"]
        self.same_rows(sample, fitting.merge(sample[["source", "image_id"]], on=["source", "image_id"], validate="one_to_one"),
            fields, "Gradient sample original fitting membership.", ["source", "image_id"])
        evidence = read(original / "oof_evidence.json")
        self.digest(original / "oof_evidence.json")
        self.check(len(plan["checkpoints"]) == 2 and {r["fold"] for r in plan["checkpoints"]} == {0, 1},
            "Gradient diagnostic checkpoint set changed.")
        for checkpoint in plan["checkpoints"]:
            fold = checkpoint["fold"]
            old = next(r for r in evidence["folds"] if r["fold"] == fold)
            self.check(local(checkpoint["path"]) == local(old["checkpoint_path"]) and checkpoint["sha256"] == old["checkpoint_sha256"],
                "Gradient diagnostic used a non-OOF checkpoint.")
            self.binding(local(checkpoint["path"]), checkpoint["sha256"], "Gradient checkpoint changed.")
            directory_fold = original / f"fold_{fold}"
            partitions = {role: pd.read_csv(directory_fold / f"{role}_manifest.csv", low_memory=False)
                for role in ("train", "selection", "oof")}
            for role, rows in partitions.items():
                self.check(rows.study_role.eq("fit").all(), "OOF diagnostic partition uses non-fitting images.")
                self.same_rows(rows, fitting.merge(rows[["source", "image_id"]], on=["source", "image_id"], validate="one_to_one"),
                    fields, "Diagnostic partition fitting membership.", ["source", "image_id"])
            for left, right in (("train", "selection"), ("train", "oof"), ("selection", "oof")):
                for key in ("split_group_id", "lesion_id", "sha256", "image_id"):
                    self.check(not set(partitions[left][key]) & set(partitions[right][key]), "Gradient OOF boundary overlap.")
                def patients(rows):
                    return {(str(r.source), str(r.patient_id).strip()) for r in rows.itertuples()
                        if not pd.isna(r.patient_id) and str(r.patient_id).strip().lower() not in {"", "unknown", "nan", "none", "null"}}
                self.check(not patients(partitions[left]) & patients(partitions[right]), "Known gradient audit patients cross OOF boundaries.")
            subset = sample.loc[sample.oof_fold.eq(fold)]
            self.same_rows(subset, partitions["oof"].merge(subset[["source", "image_id"]], on=["source", "image_id"], validate="one_to_one"),
                fields, "Gradient sample is held out from its diagnostic model.", ["source", "image_id"])
            config = read(local(checkpoint["path"]).parent / "run_config.json")
            self.check(config["weights"] == "imagenet" and config["warm_start_model"] is None
                and config["diagnosis_loss_weight"] == .25 and config["risk_loss"] == "bce" and config["label_smoothing"] == 0
                and config["risk_features"] == "image_only" and config["training_metadata_policy"] == "unknown"
                and config["image_size"] == 300, "Gradient diagnostic model recipe changed.")
        per_image = report["per_image"]
        self.check(len(per_image) == len(sample), "Missing gradient image results.")
        for record, row in zip(per_image, sample.itertuples()):
            self.check(all(str(record[key]) == str(getattr(row, key)) for key in ("source", "image_id", "lesion_id", "target", "diagnosis", "stratum"))
                and record["fold"] == row.oof_fold, "Gradient result/sample order or identity differs.")
            for key in ("feature", "projection_parameters"):
                self.check(gradient_scalar_consistent(record[key]), "Gradient scalar norm/cosine/q/sign arithmetic differs.")
        groups = []
        for fold in (0, 1):
            for stratum in ("FP", "TN", "MEL"):
                for diagnosis in ("ALL", "AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"):
                    items = [r for r in per_image if r["fold"] == fold and r["stratum"] == stratum and (diagnosis == "ALL" or r["diagnosis"] == diagnosis)]
                    if items:
                        groups.append({"fold": fold, "stratum": stratum, "diagnosis": diagnosis,
                            **{key: gradient_summary(items, key) for key in ("feature", "projection_parameters")}})
        self.compare(groups, report["groups"], "Independently aggregated gradient results.")
        batch_expected = []
        for fold in (0, 1):
            ids = sample.loc[sample.oof_fold.eq(fold), "image_id"].tolist()
            batch_expected.extend({"fold": fold, "image_ids": ids[i:i+8], "count": len(ids[i:i+8])} for i in range(0, len(ids), 8))
        self.check(len(batch_expected) == len(report["fixed_batches"]), "Gradient fixed-batch coverage changed.")
        for expected_batch, saved_batch in zip(batch_expected, report["fixed_batches"]):
            self.compare(expected_batch, saved_batch, "Gradient diagnostic batch membership.")
            self.check(gradient_scalar_consistent(saved_batch["projection_parameters"]), "Gradient batch scalar arithmetic differs.")
        passed = gradient_gate(groups)
        self.check(passed == report["auxiliary_ablation_relevance_gate_passed"], "Gradient relevance gate differs.")
        self.check(passed == marker["auxiliary_ablation_relevance_gate_passed"], "Gradient completion gate differs.")
        self.check(passed is False, "Original auxiliary-removal rejection was changed.")
        fp_groups = [r for r in groups if r["stratum"] == "FP" and r["diagnosis"] == "ALL"]
        aligned = auxiliary_increase_alignment(groups, per_image)
        self.check(aligned, "Saved fitting gradients do not support the stated local-alignment rationale.")
        counterevidence = []
        for fold in (0, 1):
            for stratum in ("FP", "TN", "MEL"):
                rows = [r for r in per_image if r["fold"] == fold and r["stratum"] == stratum]
                counterevidence.append({"fold": fold, "stratum": stratum, "n": len(rows),
                    "current_projection_reversals": sum(r["projection_parameters"]["q"] < -1 for r in rows),
                    "double_aux_linear_proxy_projection_reversals": sum(r["projection_parameters"]["q"] < -.5 for r in rows)})
        return {"completed_at_utc": report["completed_at"], "images": len(per_image),
            "original_auxiliary_removal_gate_passed": passed,
            "post_audit_auxiliary_increase_alignment_supported": aligned,
            "feature_FP_groups": fp_groups,
            "true_negative_groups": [r for r in groups if r["stratum"] == "TN" and r["diagnosis"] == "ALL"],
            "fixed_double_aux_local_linear_proxy": counterevidence,
            "gradient_execution_replayed": False, "population_interference_prevalence_estimated": False}

    def seed(self, seed, plan, frame, weights, probabilities, expected_splits):
        self.check(plan.get("auxiliary_treatment") == "double_auxiliary_loss_v1"
            and plan.get("diagnosis_loss_weights") == {"control": .25, "candidate": .5},
            "Frozen auxiliary-weight intervention differs.")
        pair = self.output / f"seed_{seed}"; report = read(pair / "report.json")
        self.check(report["seed"] == seed and report["plan_fingerprint"] == plan_fingerprint(plan),
            "BCN auxiliary-weight report plan/seed differs")
        training = {arm: self.reused_control(pair, expected_splits, plan) if seed == 42 and arm == "control" else
            self.training(pair / arm, expected_splits, plan["preregistered_at"], self.output / "policies" / f"{arm}_{seed}.json")
            for arm in ("control", "candidate")}
        initial = read(pair / "matched_initialization.json")
        self.check(training["control"]["initialization"] == training["candidate"]["initialization"] == initial["initialization"],
            "BCN auxiliary-weight matched initialization differs")
        self.check(read(training["control"]["run"] / "metadata_schema.json") == read(training["candidate"]["run"] / "metadata_schema.json"),
            "BCN auxiliary-weight matched metadata differs")
        self.check(matched_configs(training["control"]["config"], training["candidate"]["config"]),
            "BCN auxiliary-weight changed an unplanned training factor")
        for arm, tr in training.items():
            self.check(tr["config"]["seed"] == seed, "BCN auxiliary-weight seed differs")
            self.check(read(self.output / "policies" / f"{arm}_{seed}.json")["metadata_age_median"] ==
                read(tr["run"] / "metadata_schema.json")["age_median"], "BCN auxiliary-weight metadata preprocessing differs")
            self.auxiliary_recipe(tr["config"], arm)
            if arm == "candidate":
                for key in AUX_FIELDS:
                    self.check(tr["config"].get(key) == plan[key], "Auxiliary recipe differs from frozen plan.")
        gate = read(pair / "inner_selection_gate.json"); self.digest(pair / "inner_selection_gate.json")
        selected = {arm: training[arm]["selected"] for arm in training}
        passed = selection_gate(selected["control"], selected["candidate"])
        self.check(passed == gate["passed"] == report["inner_selection_gate_passed"], "Inner-only eligibility gate differs")
        self.compare({"control_score": selected["control"]["score"], "candidate_score": selected["candidate"]["score"],
            "selected_candidate_stage": selected["candidate"]["stage"], "selected_candidate_epoch": selected["candidate"]["epoch_one_based"],
            "calibration_or_scoring_used": False}, gate, "Frozen inner-selection gate evidence")
        for arm in training:
            directory = training[arm].get("origin", pair / arm)
            self.binding(directory / "selection.json", gate[f"{arm}_selection_sha256"], "Inner gate selection input changed")
            self.check(max(instant(x["finished_at"]) for x in training[arm]["attempts"] if x.get("status") == "complete") <=
                instant(gate["evaluated_at"]), "Inner gate preceded training completion")
        self.compare(gate, report["selection_gate"], "Report inner-selection gate differs")
        result = {"inner_selection_gate_passed": passed, "outer_evaluation_skipped": not passed, "training": {},
            "sampling": self.sampling(seed, frame, weights, probabilities, training)}
        for arm, tr in training.items():
            result["training"][arm] = {"selected": tr["selected"], "budgets": tr["budgets"],
                "initialization_sha256": tr["initialization"]["sha256"], "reused": seed == 42 and arm == "control"}
        self.check(report["outer_evaluation_skipped"] == (not passed), "Outer evaluation gate disclosure differs")
        if not passed:
            self.check(report["pilot_success"] is False and report["comparisons"] == {}, "Inner-rejected pair reported outer success")
            self.check(not any(key in report for key in ("scoring", "calibration", "thresholds", "bootstrap")),
                "Outer metrics invented for an inner-rejected pair")
            for name in ("frozen_operating_policy.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv"):
                self.check(not (pair / name).exists(), "Inner-rejected pair produced outer artifacts")
            for arm in ("control", "candidate"):
                for name in ("calibration", "scoring", "calibration.attempts.json", "scoring.attempts.json", "scoring_policy_binding.json"):
                    self.check(not (pair / arm / name).exists(), "Fresh outer inference followed failed inner gate")
            self.check(report.get("bcn_specificity_strictly_higher_vs_control") is None, "Unscored BCN gate must be undefined")
            result.update(pilot_success=False, comparisons={}, bcn_specificity_strictly_higher_vs_control=None)
        else:
            for arm in (("candidate",) if seed == 42 else ("control", "candidate")):
                attempts = self.attempts(pair / arm / "calibration.attempts.json")
                self.check(instant(gate["evaluated_at"]) <= min(instant(x["started_at"]) for x in attempts),
                    "Fresh calibration preceded inner gate")
            result.update(self.score_pair(seed, plan, training, report))
        return result

    def software_evidence(self):
        SourceVerifier.software_evidence(self)
        software = read(self.output / "software_verification.json")
        self.check(all(x.get("log") in software["logs_sha256"] for x in software["checks"]), "Software log missing.")
        for name, sha in software.get("reporting_source_sha256", {}).items():
            self.binding(ROOT / name, sha, "Checked binary reporting code changed.")
        for name, sha in software.get("attempt_records_sha256", {}).items():
            path = (self.output / name).resolve()
            if self.check(path.is_relative_to(self.output), "Software attempt escapes output"):
                self.binding(path, sha, "Software attempt changed.")
        for name in ("verify_bcn_aux_weight_study.py", "test_verify_bcn_aux_weight_study.py", "write_bcn_aux_weight_report.py", "test_write_bcn_aux_weight_report.py"):
            self.digest(ROOT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(); verifier = BCNAuxWeightVerifier(args.output)
    result = {}
    if not args.audit_only and not (verifier.output / "study_complete.json").exists():
        raise SystemExit("Study incomplete; final verification not written.")
    try:
        if args.audit_only:
            fitting = pd.read_csv(ORIGIN / "audit/fit_manifest.csv", low_memory=False)
            audit, _, _, _ = verifier.border_audit(fitting)
            result = {"audit": audit}
        else:
            result = verifier.run()
    except Exception as error:
        verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at": datetime.now(timezone.utc).isoformat(), "status": "passed" if not verifier.issues else "failed",
        "scope": "Independent fitting-only audit bindings, saved gradient arithmetic, matched loss-only intervention, exposure, training budget, chronology and point metrics; no image or gradient replay.",
        "checks_performed": verifier.checks, "completion_markers_checked": len(verifier.markers), "artifact_hashes_checked": len(verifier.hashes),
        "checked_sha256": {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha for path, sha in sorted(verifier.hashes.items())},
        "issues": verifier.issues, "limitations": ["Reused development and diagnostic OOF models are not independent clinical confirmation.",
            "Saved gradients are checked arithmetically, not recomputed with original images.",
            "Bootstrap configuration/bindings checked; intervals not independently rerun.",
            "Missing patient IDs prevent complete independence claims."]})
    destination = verifier.output / ("audit_independent_verification.json" if args.audit_only else "final_verification.json")
    if destination.exists():
        raise SystemExit("Existing verification preserved; archive its attempt before rerunning.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "checks_performed", "completion_markers_checked", "artifact_hashes_checked", "issues")}, indent=2))
    if verifier.issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
