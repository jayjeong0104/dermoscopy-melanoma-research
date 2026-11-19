"""Bounded MILK-only technical quality audit and byte-preserving preparation.

No model outputs or protected image pixels are read. Quantitative quality flags
require visual review and cannot automatically remove a difficult lesion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "artifacts/milk_diversity_20261107"
OUT = STUDY / "quality"
PRIOR = ROOT / "artifacts/additional_data_20261107"
ZIP = PRIOR / "downloads/milk10k.zip"
SUPPORTED = {"AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"}
INPUTS = [PRIOR / "milk10k_priority_cases_image_screened.csv",
          PRIOR / "image_overlap/image_audit.csv",
          PRIOR / "image_screened_prioritization_summary.json",
          PRIOR / "final_image_screen_verification.json",
          PRIOR / "image_overlap/image_overlap_summary.json",
          ROOT / "artifacts/training_error_study_20261104/data/base_training_manifest.csv"]
CODE = [ROOT / "prepare_milk_quality.py", ROOT / "test_prepare_milk_quality.py"]
POLICY = {
    "population": "All 4666 histopathology/binary-resolved priorities surviving local/internal image screens",
    "fitting_eligibility": "Instrument-only, primary cutaneous melanoma or explicit non-melanoma, supported eight-class auxiliary diagnosis, no technical failure; no model-based filtering",
    "metadata_exclusions": ["altered_image", "metastatic_melanoma_outside_primary_cutaneous_scope", "unsupported_auxiliary_diagnosis_for_diagnosis_matched_pilot"],
    "technical_exclusions": ["decode_failure", "nonfinite_pixels", "empty_or_constant_image"],
    "review_only_thresholds": {"mean_gray_below": 20, "mean_gray_above": 235, "gray_std_below": 8, "laplacian_variance_below": 8, "outer_5_percent_nearblack_fraction_above": .65},
    "threshold_rationale": "Conservative extreme-exposure/near-constant/very-low-detail/peripheral-darkness alerts only; not validated clinical quality cutoffs. All alerts reviewed and retained unless a demonstrable technical failure is documented. Borders, low contrast, hair, and difficult morphology are not exclusion grounds.",
    "metrics": "EXIF-transposed RGB/grayscale pixels at native resolution; gray population std; interior five-point Laplacian variance; nearblack gray<10 in outer5% rows/columns; no image edits",
    "sample": "Eight per proposed auxiliary diagnosis (including UNKNOWN), ranked by SHA256('MILK-quality-20261107|'+isic_id); all technical alerts, all altered and metastatic cases also reviewed",
    "patient_identity": "Missing patient IDs remain blank; known IL lesion groups only; no patient-independence claim",
    "diagnosis_mapping": "Preserve earlier proposed mappings and originals. AKIEC including Bowen/SCC-in-situ maps to AK following existing HAM convention; BCN harmonization remains unverified. UNKNOWN/mask0 retained in full ledger but outside this diagnosis-matched pilot.",
    "prohibited": "No protected-image display, model inference, calibration/scored/test outcomes, clinical label adjudication, or image edits",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(data, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Preserve existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(rows, path, fields=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Preserve existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metadata_reasons(row):
    reasons = []
    if row["image_screened_priority"] != "True":
        reasons.append("outside_histopathology_binary_image_screen_priority")
    if row["image_manipulation_x"] != "instrument only":
        reasons.append("altered_image")
    if row["diagnosis_full"] == "Melanoma metastasis":
        reasons.append("metastatic_melanoma_outside_primary_cutaneous_scope")
    if row["proposed_auxiliary_diagnosis"] not in SUPPORTED or row["proposed_auxiliary_mask"] != "1":
        reasons.append("unsupported_auxiliary_diagnosis_for_diagnosis_matched_pilot")
    return reasons


def quality_metrics(payload):
    with Image.open(io.BytesIO(payload)) as probe:
        fmt, mode = probe.format, probe.mode
        probe.verify()
    with Image.open(io.BytesIO(payload)) as native:
        rgb = ImageOps.exif_transpose(native).convert("RGB")
        rgb.load()
    arr = np.asarray(rgb)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    finite = bool(np.isfinite(arr).all())
    pad_y, pad_x = max(1, round(gray.shape[0] * .05)), max(1, round(gray.shape[1] * .05))
    edge_mask = np.ones(gray.shape, dtype=bool)
    edge_mask[pad_y:-pad_y, pad_x:-pad_x] = False
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    values = {"format": fmt, "native_mode": mode, "width": rgb.width, "height": rgb.height,
              "finite_pixels": finite, "gray_mean": float(gray.mean()), "gray_std": float(gray.std()),
              "gray_p01": float(np.percentile(gray, 1)), "gray_p99": float(np.percentile(gray, 99)),
              "laplacian_variance": float(lap.var()) if lap.size else 0.0,
              "nearblack_fraction": float((gray < 10).mean()),
              "nearwhite_fraction": float((gray > 245).mean()),
              "border_nearblack_fraction": float((gray[edge_mask] < 10).mean()),
              "technical_failure": ""}
    if not finite:
        values["technical_failure"] = "nonfinite_pixels"
    elif arr.size == 0 or bool(np.all(arr == arr[0, 0])):
        values["technical_failure"] = "empty_or_constant_image"
    thresholds = POLICY["review_only_thresholds"]
    flags = []
    for ok, name in [(values["gray_mean"] < thresholds["mean_gray_below"], "extreme_dark"),
                     (values["gray_mean"] > thresholds["mean_gray_above"], "extreme_bright"),
                     (values["gray_std"] < thresholds["gray_std_below"], "very_low_contrast"),
                     (values["laplacian_variance"] < thresholds["laplacian_variance_below"], "very_low_detail"),
                     (values["border_nearblack_fraction"] > thresholds["outer_5_percent_nearblack_fraction_above"], "heavy_dark_periphery")]:
        if ok:
            flags.append(name)
    if values["technical_failure"]:
        flags.append(values["technical_failure"])
    values["review_flags"] = "|".join(flags)
    return values


def expected_inputs():
    return {str(p.relative_to(ROOT)): sha(p) for p in INPUTS + CODE}


def validate_plan(plan):
    if plan["policy"] != POLICY or plan["inputs_sha256"] != expected_inputs():
        raise ValueError("Frozen quality policy/input/code changed")
    expected = json_read(PRIOR / "image_overlap/image_overlap_summary.json")["download"]["sha256"]
    if plan["archive_sha256"] != expected or sha(ZIP) != expected:
        raise ValueError("Original archive hash mismatch")


def sample_ids(rows, metrics):
    selected = {}
    for diagnosis in sorted({r["proposed_auxiliary_diagnosis"] for r in rows}):
        candidates = sorted((r for r in rows if r["proposed_auxiliary_diagnosis"] == diagnosis), key=lambda r: hashlib.sha256(("MILK-quality-20261107|" + r["isic_id"]).encode()).hexdigest())
        for row in candidates[:8]:
            selected.setdefault(row["isic_id"], set()).add("deterministic_diagnosis_sample")
    for row in rows:
        id_ = row["isic_id"]
        if metrics[id_]["review_flags"]:
            selected.setdefault(id_, set()).add("quantitative_quality_flag")
        if row["image_manipulation_x"] != "instrument only":
            selected.setdefault(id_, set()).add("altered_metadata")
        if row["diagnosis_full"] == "Melanoma metastasis":
            selected.setdefault(id_, set()).add("metastatic_scope_exclusion")
    return selected


def audit():
    plan_path = OUT / "quality_plan.json"
    if not plan_path.exists():
        save_json({"created_at_utc": now(), "training_only_data_preparation": True, "policy": POLICY,
                   "inputs_sha256": expected_inputs(), "archive_sha256": sha(ZIP)}, plan_path)
    plan = json_read(plan_path)
    validate_plan(plan)
    all_rows = read_csv(PRIOR / "milk10k_priority_cases_image_screened.csv")
    verified = json_read(PRIOR / "final_image_screen_verification.json")
    if verified["status"] != "passed" or verified["issues"]:
        raise ValueError("Prior independent image/label verification did not pass")
    for path in INPUTS:
        key = str(path.relative_to(ROOT))
        if key in verified["checked_sha256"] and sha(path) != verified["checked_sha256"][key]:
            raise ValueError(f"Verified image/label input changed: {key}")
    selected = [r for r in all_rows if r["image_screened_priority"] == "True"]
    if len(selected) != 4666 or len({r["isic_id"] for r in selected}) != 4666:
        raise ValueError("Frozen priority population changed")
    started = now()
    results = []
    with zipfile.ZipFile(ZIP) as archive:
        for idx, row in enumerate(selected):
            id_ = row["isic_id"]
            payload = archive.read(f"images/{id_}.jpg")
            digest = hashlib.sha256(payload).hexdigest()
            if digest != row["image_screened_sha256"]:
                raise ValueError(f"Image SHA changed: {id_}")
            result = {"isic_id": id_, "lesion_id": row["lesion_id"], "diagnosis": row["proposed_auxiliary_diagnosis"], "target": row["proposed_binary_target"], "sha256": digest, "file_size": len(payload)}
            try:
                result.update(quality_metrics(payload))
            except Exception as error:
                result.update({"technical_failure": "decode_failure", "review_flags": "decode_failure", "error": repr(error)})
            results.append(result)
            if (idx + 1) % 1000 == 0:
                print(f"Audited {idx + 1}/{len(selected)} MILK images", flush=True)
        save_csv(results, OUT / "quality_metrics.csv")
        lookup = {r["isic_id"]: r for r in results}
        review_ids = sample_ids(selected, lookup)
        ordered = sorted((r for r in selected if r["isic_id"] in review_ids), key=lambda r: (r["proposed_auxiliary_diagnosis"], r["isic_id"]))
        pages = []
        for offset in range(0, len(ordered), 20):
            chunk = ordered[offset:offset + 20]
            canvas = Image.new("RGB", (1500, 1100), "white")
            draw = ImageDraw.Draw(canvas)
            page_name = f"contact_sheets/page_{offset // 20 + 1:03d}.jpg"
            for cell, row in enumerate(chunk):
                id_ = row["isic_id"]
                x, y = (cell % 5) * 300, (cell // 5) * 275
                try:
                    with Image.open(io.BytesIO(archive.read(f"images/{id_}.jpg"))) as opened:
                        preview = ImageOps.exif_transpose(opened).convert("RGB")
                        preview.thumbnail((300, 225), Image.Resampling.LANCZOS)
                        canvas.paste(preview, (x, y))
                except Exception:
                    draw.text((x + 10, y + 50), "DECODE FAILURE", fill="red")
                flags = lookup[id_]["review_flags"]
                draw.text((x + 3, y + 227), f"{id_} {row['proposed_auxiliary_diagnosis']}", fill="black")
                draw.text((x + 3, y + 243), (flags or row["diagnosis_full"])[:44], fill="red" if flags else "black")
                draw.text((x + 3, y + 258), ",".join(sorted(review_ids[id_]))[:44], fill="black")
                pages.append({"isic_id": id_, "lesion_id": row["lesion_id"], "diagnosis": row["proposed_auxiliary_diagnosis"], "page": page_name, "cell": cell, "review_reason": "|".join(sorted(review_ids[id_])), "quality_flags": flags})
            destination = OUT / page_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(destination)
            canvas.save(destination, quality=95)
        save_csv(pages, OUT / "contact_sheet_manifest.csv")
    save_json({"status": "awaiting_visual_review", "started_at_utc": started, "completed_at_utc": now(), "decoded_population": len(results), "technical_failure_counts": dict(Counter(r["technical_failure"] for r in results)), "review_flag_counts_nonadditive": dict(Counter(f for r in results for f in r["review_flags"].split("|") if f)), "review_images": len(review_ids), "review_pages": len({r["page"] for r in pages}), "outputs_sha256": {str(p.relative_to(OUT)): sha(p) for p in [OUT / "quality_metrics.csv", OUT / "contact_sheet_manifest.csv", *sorted((OUT / "contact_sheets").glob("*.jpg"))]}}, OUT / "audit_complete.json")
    print(json.dumps(json_read(OUT / "audit_complete.json"), ensure_ascii=True), flush=True)


def manifest_row(row, metric, path, fields):
    diagnosis = row["proposed_auxiliary_diagnosis"]
    target = int(float(row["proposed_binary_target"]))
    if target not in {0, 1} or target != int(diagnosis == "MEL"):
        raise ValueError("Explicit binary and auxiliary diagnoses disagree")
    result = {field: "" for field in fields}
    group = "MILK10k::" + row["lesion_id"]
    # The challenge supplement explicitly supplies trunk where the archive field
    # is blank; retain both originals, and never infer a site from the pixels.
    site = row["anatom_site_general"] or {"trunk": "torso", "hand": "acral", "foot": "acral"}.get(row["site"], "unknown")
    result.update(source="MILK10k", image_id=row["isic_id"], lesion_id=group,
                  source_lesion_id=row["lesion_id"], split_group_id=group, patient_id="", source_patient_id="",
                  patient_identity_missing="1", patient_group=group, grouping_basis="known_lesion_patient_unavailable",
                  image_path=str(path.resolve()), diagnosis=diagnosis, target=target, binary_target=target,
                  target_name="melanoma" if target else "not_melanoma", melanoma_label=target,
                  diagnosis_label_available=1, age_approx=row["age_approx"], sex=row["sex"], anatom_site_general=site,
                  diagnosis_method="histopathology", diagnosis_method_original=row["diagnosis_confirm_type"],
                  risk_group="malignant" if diagnosis in {"BCC", "MEL", "SCC"} else "premalignant" if diagnosis == "AK" else "benign",
                  high_risk_label=int(diagnosis in {"AK", "BCC", "MEL", "SCC"}),
                  file_size=path.stat().st_size, sha256=sha(path), dhash=row["image_screened_dhash"],
                  width=metric["width"], height=metric["height"], modified_ns=path.stat().st_mtime_ns,
                  image_type="dermoscopic", split="train", study_role="fit", original_fold="additional_fitting_only",
                  **{"copyright-license": row["copyright_license"]},
                  attribution=row["attribution"], original_diagnosis_full=row["diagnosis_full"], original_source_class=row["source_class"],
                  original_anatom_site_general=row["anatom_site_general"], original_supplement_site=row["site"],
                  original_image_manipulation=row["image_manipulation_x"], original_binary_label=row["proposed_binary_target"],
                  original_auxiliary_mask=row["proposed_auxiliary_mask"], skin_tone_class_original=row["skin_tone_class"])
    return result


def finalize():
    plan = json_read(OUT / "quality_plan.json")
    validate_plan(plan)
    completion = json_read(OUT / "audit_complete.json")
    for name, expected in completion["outputs_sha256"].items():
        if sha(OUT / name) != expected:
            raise ValueError(f"Audit output changed: {name}")
    review = json_read(OUT / "visual_review.json")
    pages = read_csv(OUT / "contact_sheet_manifest.csv")
    if set(review["reviewed_page_sha256"]) != {r["page"] for r in pages}:
        raise ValueError("Every contact sheet must be visually reviewed")
    for name, digest in review["reviewed_page_sha256"].items():
        if sha(OUT / name) != digest:
            raise ValueError("Reviewed contact sheet hash mismatch")
    if review["clinical_label_adjudication"] is not False or review["protected_data_used"] is not False:
        raise ValueError("Review scope changed")
    metrics = {r["isic_id"]: r for r in read_csv(OUT / "quality_metrics.csv")}
    flagged = {k for k, r in metrics.items() if r["review_flags"]}
    if set(review["flagged_image_dispositions"]) != flagged:
        raise ValueError("Every flagged image needs explicit disposition")
    rows = read_csv(PRIOR / "milk10k_priority_cases_image_screened.csv")
    base_fields = list(read_csv(INPUTS[-1])[0])
    extracted, ledger = [], []
    image_dir = STUDY / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as archive:
        for row in rows:
            id_ = row["isic_id"]
            metric = metrics.get(id_)
            reasons = metadata_reasons(row)
            if metric:
                if metric["technical_failure"]:
                    reasons.append(metric["technical_failure"])
                if id_ in flagged:
                    disposition = review["flagged_image_dispositions"][id_]
                    if disposition["decision"] != ("exclude_technical_failure" if metric["technical_failure"] else "retain_quality_flag"):
                        raise ValueError(f"Unjustified quality exclusion/acceptance: {id_}")
            if not reasons:
                if not metric:
                    raise ValueError("Eligible row lacks quality audit")
                path = image_dir / f"{id_}.jpg"
                payload = archive.read(f"images/{id_}.jpg")
                if hashlib.sha256(payload).hexdigest() != row["image_screened_sha256"]:
                    raise ValueError("Original image hash changed")
                if path.exists():
                    if sha(path) != row["image_screened_sha256"]:
                        raise ValueError("Existing extraction differs")
                else:
                    path.write_bytes(payload)
                extracted.append(manifest_row(row, metric, path, base_fields))
            ledger.append({**row, "quality_audited": bool(metric), "quality_flags": metric["review_flags"] if metric else "", "technical_failure": metric["technical_failure"] if metric else "", "pilot_eligible": not reasons, "pilot_exclusion_reasons": "|".join(reasons), "original_binary_label_preserved": row["proposed_binary_target"], "patient_independence_certified": False})
    if {p.stem for p in image_dir.glob("*.jpg")} != {r["image_id"] for r in extracted}:
        raise ValueError("Extraction directory contains images outside eligible manifest")
    save_csv(ledger, OUT / "quality_review_ledger.csv")
    save_csv(extracted, OUT / "eligible_training_manifest.csv")
    summary = {"status": "complete", "completed_at_utc": now(), "quality_audited_images": len(metrics), "all_priority_images_decoded": len(metrics) == 4666,
               "eligible_images": len(extracted), "eligible_lesions": len({r["lesion_id"] for r in extracted}), "known_patients": 0,
               "eligible_diagnosis_counts": dict(Counter(r["diagnosis"] for r in extracted)), "eligible_binary_counts": dict(Counter(str(r["target"]) for r in extracted)),
               "priority_exclusion_reasons_nonadditive": dict(Counter(reason for r in ledger if r["image_screened_priority"] == "True" for reason in r["pilot_exclusion_reasons"].split("|") if reason)),
               "quality_flag_counts_nonadditive": completion["review_flag_counts_nonadditive"], "technical_failure_counts": completion["technical_failure_counts"],
               "review_images": completion["review_images"], "review_pages": completion["review_pages"], "extracted_bytes": sum(int(r["file_size"]) for r in extracted),
               "original_archive_and_labels_preserved": True, "image_transforms_applied_to_extracted_files": False,
               "patient_independence_certified": False, "clinical_label_adjudication": False, "protected_outcomes_used": False,
               "limitations": ["All priorities technically decoded; visual review covers all fixed flags and the fixed diagnosis-stratified sample, not full clinical review of every image.", "Missing patient/institution IDs prevent full patient or institutional independence certification.", "Brightness, blur and border metrics are review prompts only; no clinical quality thresholds or context-completeness guarantees.", "Unknown auxiliary diagnoses and metastases remain correctly labeled in full ledger but outside the fixed diagnosis-matched pilot.", "AKIEC/Bowen-to-AK follows HAM convention; BCN subtype harmonization remains unresolved.", "This manifest is fitting-only research data, not evidence of model improvement or clinical suitability."]}
    save_json(summary, OUT / "quality_summary.json")
    paths = [OUT / "quality_plan.json", OUT / "quality_metrics.csv", OUT / "audit_complete.json", OUT / "contact_sheet_manifest.csv", OUT / "visual_review.json", OUT / "quality_review_ledger.csv", OUT / "eligible_training_manifest.csv", OUT / "quality_summary.json", *sorted((OUT / "contact_sheets").glob("*.jpg"))]
    save_json({"status": "complete", "completed_at_utc": now(), "scope": "MILK fitting-only technical/visual quality preparation; no model outputs or protected outcomes",
               "inputs_sha256": plan["inputs_sha256"], "archive_sha256": plan["archive_sha256"], "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in CODE},
               "outputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths},
               "extracted_image_sha256": {r["image_id"]: r["sha256"] for r in extracted}, "eligible_images": len(extracted), "protected_outcomes_used": False,
               "patient_independence_certified": False}, OUT / "quality_complete.json")
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.audit == args.finalize:
        parser.error("Choose exactly one of --audit or --finalize")
    audit() if args.audit else finalize()
