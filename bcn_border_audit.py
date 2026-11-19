"""Fitting-only BCN optical-framing audit; no model inference or label changes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import wilcoxon

from artifact_io import atomic_output, save_csv

ROOT = Path(__file__).resolve().parent
ORIGIN = ROOT / "artifacts/training_error_study_20261104/audit"
OUTPUT = ROOT / "artifacts/bcn_border_20261106/audit"
RULE = {"name": "symmetric_dark_trim_v1", "bright_support": "maxRGB>20 on original decoded RGB uint8",
        "decoder": "tf.io.decode_jpeg(channels=3), default DCT, same as frozen trainer",
        "threshold": 20, "padding_fraction": .02, "maximum_trim_fraction_each_side": .10,
        "formula": "q=max(0,min(0.10,min(top/H,bottom/H,left/W,right/W)-0.02)); dy=floor(q*H); dx=floor(q*W); crop equal dy top/bottom and dx left/right",
        "all_dark_fallback": "unchanged", "source_or_label_condition": False,
        "resizing_after_crop": "unchanged bilinear square resize; no stretch-policy change"}
INPUT_NAMES = ("fit_manifest.csv", "oof_predictions.csv", "oof_image_predictions.csv", "image_descriptors.csv", "audited_lesions.csv", "oof_evidence.json", "audit_plan.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def local(value):
    value = str(value).replace("\\", "/")
    if os.name != "nt" and re.match(r"^[A-Za-z]:/", value):
        return Path("/mnt/"+value[0].lower()+value[2:])
    return Path(value)


def geometry(rgb):
    """Audit implementation independent of TensorFlow; exact original-pixel proof."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected original uint8 RGB pixels.")
    h, w = rgb.shape[:2]
    bright = rgb.max(axis=2) > RULE["threshold"]
    ys, xs = np.flatnonzero(bright.any(axis=1)), np.flatnonzero(bright.any(axis=0))
    if not len(xs):
        top = bottom = left = right = 0
        fraction = 0.
    else:
        top, bottom = int(ys[0]), int(h-1-ys[-1])
        left, right = int(xs[0]), int(w-1-xs[-1])
        fraction = max(0., min(.10, min(top/h, bottom/h, left/w, right/w)-.02))
    dy, dx = math.floor(fraction*h), math.floor(fraction*w)
    removed = np.ones((h, w), dtype=bool)
    removed[dy:h-dy, dx:w-dx] = False
    lost = int(bright[removed].sum())
    maximum = int(rgb[removed].max()) if removed.any() else 0
    if lost or maximum > 20 or dx > math.floor(.1*w) or dy > math.floor(.1*h):
        raise ValueError("Conservative trim violated original-pixel preservation.")
    return {"width": w, "height": h, "support_top_margin": top, "support_bottom_margin": bottom,
            "support_left_margin": left, "support_right_margin": right, "trim_fraction": fraction,
            "trim_x": dx, "trim_y": dy, "changed": bool(dx or dy),
            "bright_pixels": int(bright.sum()), "bright_pixels_removed": lost,
            "removed_pixels": int(removed.sum()), "maximum_removed_channel": maximum,
            "area_removed_fraction": float(removed.mean()), "all_dark_fallback": not bool(bright.any())}


def decode_rgb(raw):
    import tensorflow as tf
    return tf.io.decode_jpeg(raw, channels=3).numpy()


def verify_inputs():
    marker = read(ORIGIN / "audit_complete.json")
    if marker.get("status") != "complete":
        raise ValueError("Original fitting audit incomplete.")
    bound = {**marker["input_sha256"], **marker["outputs_sha256"]}
    inputs = {}
    for name in INPUT_NAMES:
        actual = sha(ORIGIN/name)
        if bound.get(name) != actual:
            raise ValueError("Original fitting audit input changed: "+name)
        inputs[(ORIGIN/name).relative_to(ROOT).as_posix()] = actual
    inputs[(ORIGIN/"audit_complete.json").relative_to(ROOT).as_posix()] = sha(ORIGIN/"audit_complete.json")
    fit = pd.read_csv(ORIGIN/"fit_manifest.csv")
    images = pd.read_csv(ORIGIN/"oof_image_predictions.csv")
    descriptors = pd.read_csv(ORIGIN/"image_descriptors.csv")
    lesions = pd.read_csv(ORIGIN/"audited_lesions.csv")
    if not fit.study_role.eq("fit").all() or not fit.original_fold.isin([2, 3, 4]).all():
        raise ValueError("Image audit includes non-fitting rows.")
    if not images.study_role.eq("audit_oof").all() or not images.oof_fold.isin([0, 1]).all():
        raise ValueError("Predictions are not fitting-only OOF.")
    identity = ["source", "image_id", "lesion_id", "split_group_id", "target", "diagnosis", "sha256"]
    pd.testing.assert_frame_equal(fit[identity].sort_values(identity[:2]).reset_index(drop=True),
                                  images[identity].sort_values(identity[:2]).reset_index(drop=True), check_dtype=False)
    if images.duplicated(identity[:2]).any() or descriptors.duplicated(identity[:2]).any():
        raise ValueError("Duplicated image identity.")
    image_data = images.merge(descriptors, on=["source", "image_id", "lesion_id", "sha256"], validate="one_to_one")
    if len(image_data) != len(fit):
        raise ValueError("Descriptor identities incomplete.")
    image_data["high_border_dark"] = image_data.border_dark_fraction.ge(.5)
    p = image_data.direct_probability.clip(1e-6, 1-1e-6)
    image_data["logit"] = np.log(p/(1-p))
    return inputs, fit, image_data, lesions


def associations(lesions, images):
    negatives = lesions.loc[lesions.source.eq("BCN20000") & lesions.target.eq(0)]
    strata, standards = [], []
    for (fold, dx), group in negatives.groupby(["oof_fold", "diagnosis"], sort=True):
        row = {"oof_fold": int(fold), "diagnosis": dx, "total": len(group)}
        for flag, label in ((False, "low_border"), (True, "high_border")):
            part = group.loc[group.high_border_dark.eq(flag)]
            row[label+"_n"] = len(part)
            row[label+"_fp"] = int(part.false_positive.sum())
            row[label+"_fpr"] = float(part.false_positive.mean()) if len(part) else None
        row["fpr_change"] = (row["high_border_fpr"]-row["low_border_fpr"]
                             if row["high_border_n"] and row["low_border_n"] else None)
        strata.append(row)
    for fold in sorted(negatives.oof_fold.unique()):
        part = [r for r in strata if r["oof_fold"] == fold and r["fpr_change"] is not None]
        standards.append({"oof_fold": int(fold), "standardized_fpr_change":
                          sum(r["total"]*r["fpr_change"] for r in part)/sum(r["total"] for r in part),
                          "supported_negatives": sum(r["total"] for r in part)})
    pairs, paired_summary = [], []
    for (target, fold), group in images.loc[images.source.eq("BCN20000")].groupby(["target", "oof_fold"]):
        piv = group.groupby(["lesion_id", "high_border_dark"]).logit.mean().unstack()
        if False not in piv or True not in piv:
            continue
        piv = piv.dropna(subset=[False, True])
        delta = piv[True]-piv[False]
        for identity, value in delta.items():
            pairs.append({"lesion_id": identity, "target": int(target), "oof_fold": int(fold),
                          "low_border_mean_logit": float(piv.loc[identity, False]),
                          "high_border_mean_logit": float(piv.loc[identity, True]), "logit_change": float(value)})
        paired_summary.append({"target": int(target), "oof_fold": int(fold), "paired_lesions": len(piv),
                               "mean_logit_change": float(delta.mean()), "median_logit_change": float(delta.median()),
                               "positive_change_fraction": float(delta.gt(0).mean()),
                               "wilcoxon_p_descriptive": float(wilcoxon(delta).pvalue) if delta.ne(0).any() else 1.})
    return {"within_diagnosis_fold": strata, "diagnosis_standardized": standards,
            "within_same_lesion": paired_summary,
            "interpretation": "Exploratory associations, not multiplicity-adjusted. Same-lesion comparisons remove recorded diagnosis/lesion identity confounding but not view, magnification, imaging device or capture conditions."}, pd.DataFrame(pairs)


def scan_images(fit, output, plan):
    parts = [fit.loc[fit.source.eq("BCN20000")].sort_values("image_id")]
    for source_name in ("HAM10000", "DERM12345"):
        parts.append(fit.loc[fit.source.eq(source_name)].sort_values(["sha256", "image_id"]).head(128))
    source = pd.concat(parts, ignore_index=True)
    chunk_dir = output/"descriptor_chunks"
    chunk_dir.mkdir(exist_ok=True)
    parts = []
    for start in range(0, len(source), 128):
        records = source.iloc[start:start+128].to_dict("records")
        key = fingerprint({"plan": fingerprint(plan), "identities": [{k: r[k] for k in
                          ("source", "image_id", "lesion_id", "sha256")} for r in records]})
        path = chunk_dir/f"bounds_{start:06d}.json"
        cached = read(path) if path.exists() else None
        if cached is not None and (cached.get("key") != key or len(cached.get("rows", [])) != len(records)):
            raise ValueError("Geometry cache binding changed.")
        def measure(item):
            index, row = item
            raw = local(row["image_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Original image bytes changed: "+row["image_id"])
            if cached is not None:
                value = cached["rows"][index]
                if any(value[k] != row[k] for k in ("source", "image_id", "lesion_id", "sha256", "target", "diagnosis")):
                    raise ValueError("Cached geometry identity changed.")
                return value
            rgb = decode_rgb(raw)
            result = {key: row[key] for key in ("source", "image_id", "lesion_id", "sha256", "target", "diagnosis")}
            result.update(geometry(rgb))
            if result["width"] != row["width"] or result["height"] != row["height"]:
                raise ValueError("Image dimensions changed.")
            return result
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(measure, enumerate(records)))
        if cached is None:
            save_json(path, {"key": key, "rows": rows})
        parts.extend(rows)
        changed = sum(r["changed"] for r in parts)
        print(f"BCN fixed-rule feasibility: {len(parts)}/{len(source)} verified; {changed} changed", flush=True)
    return pd.DataFrame(parts)


def contact_sheets(feasibility, applicability, fit, output):
    cases = []
    for target in (0, 1):
        group = feasibility.loc[feasibility.target.eq(target)]
        selections = {"high_trim": group.loc[group.changed].sort_values(["area_removed_fraction", "image_id"], ascending=[False, True]).head(2),
                      "moderate_trim": group.loc[group.trim_fraction.between(.025, .075)].sort_values("image_id").head(2),
                      "null": group.loc[~group.changed].sort_values("image_id").head(2)}
        for category, selected in selections.items():
            for row in selected.to_dict("records"):
                row["sample_category"] = category
                cases.append(row)
    for source_name, group in applicability.groupby("source", sort=True):
        first = group.sort_values(["area_removed_fraction", "image_id"], ascending=[False, True]).head(1)
        second = group.loc[~group.image_id.isin(first.image_id) & ~group.changed].sort_values("image_id").head(1)
        for category, selected in (("other_source_max_trim", first), ("other_source_null", second)):
            for row in selected.to_dict("records"):
                row["sample_category"] = category
                cases.append(row)
    selected = pd.DataFrame(cases).merge(fit[["source", "image_id", "image_path"]], on=["source", "image_id"], validate="many_to_one")
    files = []
    for page in range(math.ceil(len(selected)/4)):
        rows = selected.iloc[page*4:(page+1)*4]
        canvas = Image.new("RGB", (960, 4*310), "white")
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(rows.to_dict("records")):
            raw = local(row["image_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Contact-sheet source changed.")
            image = Image.fromarray(decode_rgb(raw))
            dx, dy = int(row["trim_x"]), int(row["trim_y"])
            crop = image.crop((dx, dy, image.width-dx, image.height-dy))
            for col, view in enumerate((image, crop)):
                view.thumbnail((285, 270), Image.Resampling.BILINEAR)
                canvas.paste(view, (col*480+5, index*310+35))
            caption = f"{row['source']} {row['image_id']} {row['diagnosis']} {row['sample_category']} trim={dx}px area={100*row['area_removed_fraction']:.1f}%"
            draw.text((5, index*310+4), caption, fill="black")
            draw.text((5, index*310+20), "Original", fill="black")
            draw.text((485, index*310+20), "Fixed symmetric dark trim", fill="black")
        path = output/f"context_sheet_{page+1}.png"
        with atomic_output(path) as temporary:
            canvas.save(temporary, format="PNG")
        files.append(path)
    save_csv(selected, output/"contact_sheet_manifest.csv")
    return files, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(); output = args.output.resolve()
    if not output.is_relative_to(ROOT/"artifacts"):
        raise ValueError("Audit output must remain inside project artifacts.")
    if (output/"audit_complete.json").exists():
        raise ValueError("Completed audit preserved; do not overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    inputs, fit, images, lesions = verify_inputs()
    code = {"bcn_border_audit.py": sha(Path(__file__)), "test_bcn_border_audit.py": sha(ROOT/"test_bcn_border_audit.py")}
    plan = {"version": 1, "rule": RULE, "scope": "Original fitting images only; all BCN plus fixed128 each HAM/DERM for applicability. Original fitting OOF and descriptors only.",
            "inputs_sha256": inputs, "code_sha256": code,
            "runtime": {"python": sys.version, "packages": {name: importlib.metadata.version(name) for name in
                        ("tensorflow", "numpy", "pandas", "scipy", "Pillow")}, "gpu_devices": []},
            "sample_selection": {"BCN20000": "all original fitting images sorted image_id", "HAM10000": "sort sha256,image_id ascending;first128original fitting images", "DERM12345": "sort sha256,image_id ascending;first128original fitting images", "outcome_based": False},
            "contact_sheet_rule": "BCN per binary target:2largest-area trims(ties image ID),2first image IDs with fraction .025–.075,and2first null image IDs. Other sources each largest-area trim and firstdistinct null image ID. No prediction-based visual sample selection."}
    path = output/"audit_plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Frozen audit plan changed.")
    if not path.exists(): save_json(path, plan)
    start = time.monotonic()
    association, pairs = associations(lesions, images)
    save_csv(pairs, output/"within_lesion_pairs.csv")
    measured = scan_images(fit, output, plan)
    feasibility = measured.loc[measured.source.eq("BCN20000")].reset_index(drop=True)
    applicability = measured.loc[~measured.source.eq("BCN20000")].reset_index(drop=True)
    save_csv(feasibility, output/"feasibility.csv")
    save_csv(applicability, output/"applicability.csv")
    sheets, selected = contact_sheets(feasibility, applicability, fit, output)
    bcn = fit.loc[fit.source.eq("BCN20000")]
    bcn_lesions = lesions.loc[lesions.source.eq("BCN20000")]
    changed = feasibility.loc[feasibility.changed]
    guards = {"training_rows_only": bool(fit.study_role.eq("fit").all()),
              "original_train_folds_only": bool(fit.original_fold.isin([2,3,4]).all()),
              "oof_rows_only": bool(images.study_role.eq("audit_oof").all()),
              "all_bcn_image_hashes_verified": len(feasibility) == len(bcn),
              "all_other_source_samples_verified": len(applicability) == 256,
              "no_above20_pixels_removed": bool(measured.bright_pixels_removed.eq(0).all()),
              "all_removed_channels_at_most20": bool(measured.maximum_removed_channel.le(20).all()),
              "trim_each_side_at_most10percent": bool((measured.trim_x.le(np.floor(.1*measured.width)) & measured.trim_y.le(np.floor(.1*measured.height))).all()),
              "fixed_rule_uses_no_source_or_label": RULE["source_or_label_condition"] is False}
    if not all(guards.values()): raise ValueError("Audit guard failed.")
    completed_at = datetime.now(timezone.utc).isoformat()
    result = {"completed_at": completed_at, "completed_at_utc": completed_at, "training_only": True,
              "scored_or_calibration_data_used": False, "original_images_modified": False,
              "labels_modified": False, "model_inference_run": False, "rule": RULE,
              "inputs_sha256": inputs, "code_sha256": code, "guards": guards,
              "input": {"path": (ORIGIN/"fit_manifest.csv").relative_to(ROOT).as_posix(),
                        "sha256": sha(ORIGIN/"fit_manifest.csv"), "non_fitting_rows_used_for_statistics": False},
              "sample_selection": plan["sample_selection"],
              "other_source_applicability": applicability.groupby("source").agg(images=("image_id","size"),changed=("changed","sum"),maximum_area_removed=("area_removed_fraction","max")).reset_index().to_dict("records"),
              "support": {"images": len(bcn), "recorded_lesions": bcn.lesion_id.nunique(),
                  "melanoma_images": int(bcn.target.sum()), "melanoma_lesions": int(bcn_lesions.target.sum()),
                  "negative_lesions": int(bcn_lesions.target.eq(0).sum()),
                  "resolution_counts": bcn.groupby(["width", "height"]).size().rename("images").reset_index().to_dict("records"),
                  "missing_patient_ids": int(bcn.patient_id.isna().sum()),
                  "diagnosis_method_counts": bcn.diagnosis_method.fillna("missing").value_counts().to_dict()},
              "associations": association,
              "feasibility": {"changed_images": len(changed), "changed_lesions": changed.lesion_id.nunique(),
                  "by_target": feasibility.groupby("target").agg(images=("image_id","size"),changed=("changed","sum")).reset_index().to_dict("records"),
                  "mean_area_removed": float(feasibility.area_removed_fraction.mean()),
                  "maximum_area_removed": float(feasibility.area_removed_fraction.max()),
                  "all_dark_fallback_images": int(feasibility.all_dark_fallback.sum()),
                  "zero_bright_pixel_loss": True},
              "visual_context": {"cases": len(selected), "sheets": [p.name for p in sheets],
                  "human_visual_review_pending": True, "clinical_segmentation_available": False,
                  "below20_caveat": "Pixel-bound proof preserves all channels>20 and2%padding; it is not a clinical tissue segmentation. Very dark tissue below20 could exist in removed rows; visual review is necessary and incomplete."},
              "elapsed_seconds": time.monotonic()-start,
              "interpretation": "Repeated within-source/fold and same-lesion associations justify one conservative framing experiment. They do not establish black borders as the sole cause; framing, lesion pixel coverage, device, magnification and label uncertainty remain entangled.",
              "complete_patient_independence": False}
    save_json(output/"audit.json", result)
    files = [output/name for name in ("audit.json", "audit_plan.json", "feasibility.csv", "applicability.csv", "within_lesion_pairs.csv", "contact_sheet_manifest.csv")]+sheets
    files += sorted((output/"descriptor_chunks").glob("*.json"))
    save_json(output/"audit_complete.json", {"status": "complete", "completed_at": result["completed_at"], "completed_at_utc": result["completed_at_utc"],
              "training_only": True, "inputs_sha256": inputs, "code_sha256": code,
              "outputs_sha256": {p.relative_to(output).as_posix(): sha(p) for p in files}})
    print(json.dumps({"support": result["support"], "feasibility": result["feasibility"], "guards": guards}, indent=2))


if __name__ == "__main__":
    main()
