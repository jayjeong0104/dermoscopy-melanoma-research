"""Identity-only local overlap inventory; no model output reads or inference."""
from pathlib import Path
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
IDENTITY_FIELDS = {"source", "image_id", "isic_id", "image_name", "lesion_id", "source_lesion_id", "patient_id", "source_patient_id", "sha256", "md5", "dhash", "image_path", "width", "height", "study_role", "original_fold", "split", "image_type", "bcn_filename", "diagnosis_label_available", "diagnosis_method", "diagnosis_confirm_type"}


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean(value):
    text = str(value or "").strip()
    return "" if text.lower() in {"nan", "none", "null", "unknown", "unspecified"} else text


def bare(value):
    return clean(value).split("::")[-1]


def main():
    records = {}; inputs = {}; summaries = []; physical_hashes = []
    def rows(relative, delimiter=","):
        path = ROOT / relative
        inputs[relative] = file_sha(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter)
            # Immediately discard labels and any columns outside the identity allowlist.
            return [{k: v for k, v in row.items() if k in IDENTITY_FIELDS} for row in reader]

    def add(row, provenance, role, source=None):
        source = source or row.get("source") or ""
        image_id = clean(row.get("image_id") or row.get("isic_id") or row.get("image_name") or row.get("bcn_filename"))
        image_id = Path(image_id).stem
        if not source or not image_id:
            raise ValueError((source, image_id, provenance))
        key = (source, image_id)
        record = records.setdefault(key, {"source": source, "image_id": image_id,
            "isic_id": image_id if re.fullmatch(r"ISIC_\d+", image_id) else "",
            **{name: set() for name in ("lesion_ids", "patient_ids", "sha256", "md5", "dhash", "image_paths", "roles", "provenance", "width_height", "verification_methods", "auxiliary_supervision")}})
        record["roles"].add(role); record["provenance"].add(provenance)
        for name, values in {
            "lesion_ids": (row.get("source_lesion_id"), row.get("lesion_id")),
            "patient_ids": (row.get("source_patient_id"), row.get("patient_id")),
            "sha256": (row.get("sha256"),), "md5": (row.get("md5"),), "dhash": (row.get("dhash"),),
            "image_paths": (row.get("image_path"),),
            "verification_methods": (row.get("diagnosis_method"), row.get("diagnosis_confirm_type")),
            "auxiliary_supervision": (row.get("diagnosis_label_available"),),
        }.items():
            record[name].update(bare(v) if name in {"lesion_ids", "patient_ids"} else clean(v) for v in values if clean(v))
        if clean(row.get("width")) and clean(row.get("height")):
            record["width_height"].add(f"{row['width']}x{row['height']}")

    def ingest(relative, role, source=None, delimiter=","):
        values = rows(relative, delimiter)
        for row in values:
            add(row, relative, role(row) if callable(role) else role, source)
        summaries.append({"path": relative, "rows": len(values), "sources": dict(Counter(source or r.get("source", "") for r in values)),
            "sha256": inputs[relative], "role": role if isinstance(role, str) else "row-specific"})
        return values

    clean_manifest = "artifacts/pipeline_review_20261005/clean_melanoma_manifest.csv"
    base = ingest(clean_manifest, "clean_base_retained")
    ingest("artifacts/training_error_study_20261104/data/base_training_manifest.csv", lambda r: "current_" + clean(r.get("study_role")))
    for role in ("model_selection", "calibration", "scored"):
        ingest(f"artifacts/training_error_study_20261104/data/{role}_manifest.csv", "current_" + role)
    ingest("data/combined_ham_bcn/integrity_cache.csv", "raw_local_including_excluded")
    ingest("data/combined_ham_bcn_derm12345_siim2020/siim_integrity_cache.csv", "raw_local_siim_including_excluded")
    retained = ingest("data/combined_ham_bcn_derm12345_siim2020/combined_manifest.csv", "historical_combined_retained")
    ingest("artifacts/siim_diversity_20261104/data/augmented_training_manifest.csv", lambda r: "siim_pilot_" + clean(r.get("study_role")))
    raw_siim = ingest("data/siim_isic2020/ISIC_2020_Training_GroundTruth_v2.csv", "official_siim_training_metadata", "SIIM_ISIC_2020")
    ingest("data/derm12345/derm12345_metadata_train.tab", "official_derm_train", "DERM12345", "\t")
    ingest("data/derm12345/derm12345_metadata_test.tab", "protected_derm_official_test_previously_inspected", "DERM12345", "\t")
    ingest("data/combined_ham_bcn_derm12345/excluded_test_patient_overlap.csv", "excluded_train_known_test_patient_overlap", "DERM12345")
    hiba = ingest("data/hiba_external/metadata.csv", "protected_hiba_collection_metadata", "HIBA")
    ingest("artifacts/hiba_external_20261003/evaluation_manifest.csv", "protected_hiba_dermoscopy_previously_inspected", "HIBA")
    # The raw HAM and BCN source tables preserve IDs that canonical duplicate removal may discard.
    ingest("HAM10000_metadata.csv", "official_ham_metadata", "HAM10000")
    bcn_path = Path("D:/SkinCancerData/BCN20000/bcn_20k_train.csv")
    inputs[str(bcn_path)] = file_sha(bcn_path)
    with bcn_path.open(encoding="utf-8-sig", newline="") as stream:
        raw_bcn = [{k: v for k, v in row.items() if k in IDENTITY_FIELDS} for row in csv.DictReader(stream)]
    for row in raw_bcn:
        add(row, str(bcn_path), "official_bcn_local_train", "BCN20000")
    summaries.append({"path": str(bcn_path), "rows": len(raw_bcn), "sources": {"BCN20000": len(raw_bcn)}, "sha256": inputs[str(bcn_path)], "role": "official_bcn_local_train"})

    # Hash only original local images missing an existing SHA record. No decoding,
    # visual inspection, labels, predictions or model execution occurs here.
    def hash_image(path):
        sha = hashlib.sha256(); md5 = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                sha.update(chunk); md5.update(chunk)
        physical_hashes.append({"path": str(path), "sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": path.stat().st_size})
        return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "image_path": str(path)}
    derm_files = {p.stem: p for p in Path("D:/SkinCancerData/DERM12345").rglob("*.jpg")}
    for (source, image_id), record in list(records.items()):
        if source == "DERM12345" and not record["sha256"] and image_id in derm_files:
            add({"image_id": image_id, **hash_image(derm_files[image_id])}, "original_file_hash_only", "local_bytes_hashed", source)
    ph2 = sorted((ROOT / "PH2Dataset/PH2 Dataset images").glob("*/*_Dermoscopic_Image/*.bmp"))
    for path in ph2:
        add({"image_id": path.stem, "lesion_id": path.stem, **hash_image(path)}, "original_PH2_dermoscopy_file_hash_only", "protected_ph2_previously_inspected", "PH2")
    assert len(ph2) == 200

    output_rows = []
    for key, record in sorted(records.items()):
        output_rows.append({name: "|".join(sorted(value)) if isinstance(value, set) else value for name, value in record.items()})
    destination = OUT / "canonical_identity_union.csv"
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0])); writer.writeheader(); writer.writerows(output_rows)
    source_stats = []
    for source in sorted({s for s, _ in records}):
        values = [r for (s, _), r in records.items() if s == source]
        source_stats.append({"source": source, "image_ids": len(values), "isic_ids": sum(bool(r["isic_id"]) for r in values),
            "with_sha256": sum(bool(r["sha256"]) for r in values), "with_md5": sum(bool(r["md5"]) for r in values),
            "known_patient_ids": len(set().union(*(r["patient_ids"] for r in values))), "images_missing_patient_id": sum(not r["patient_ids"] for r in values),
            "recorded_lesion_ids": len(set().union(*(r["lesion_ids"] for r in values))), "images_missing_lesion_id": sum(not r["lesion_ids"] for r in values),
            "multiple_sha_for_same_source_image_id": sum(len(r["sha256"]) > 1 for r in values),
            "roles": dict(Counter(role for r in values for role in r["roles"]))})
    hash_groups = defaultdict(list)
    for key, record in records.items():
        for sha in record["sha256"]:
            hash_groups[sha].append(key)
    cross_source_hashes = [{"sha256": sha, "identities": keys} for sha, keys in hash_groups.items() if len({k[0] for k in keys}) > 1]
    metadata = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "Identity, provenance and byte hashes only; no model output or protected prediction/outcome reads, no model inference, no downloads or training.",
        "canonical_key": ["source", "image_id"], "canonical_rows": len(records), "source_counts": source_stats, "input_records": summaries,
        "input_sha256": inputs, "canonical_identity_union_sha256": file_sha(destination), "code_sha256": file_sha(Path(__file__)),
        "newly_hashed_original_images": len(physical_hashes), "newly_hashed_bytes": sum(r["bytes"] for r in physical_hashes),
        "cross_source_exact_hash_groups": cross_source_hashes,
        "limitations": ["Previously recorded SHA hashes are provenance-bound, not all original image bytes freshly rehashed.",
            "HAM and BCN lack patient IDs; DERM has patient IDs but no original lesion IDs, so image-level lesion IDs are proxies.",
            "BCN legacy image names lack a verified ISIC-ID crosswalk. PH2 has local image/lesion proxies, not patient IDs.",
            "Source-local patient identifiers are not automatically globally linked; raw identifier matches require metadata review.",
            "HIBA full collection metadata includes non-dermoscopic images; only its protected dermoscopy subset has cached hashes here.",
            "MD5 is unavailable for most cached images, so a remote MD5 cannot be compared with a local SHA256.",
            "Exact byte/hash absence does not exclude recompressed, cropped or renamed variants; perceptual matches need manual adjudication.",
            "All local source collections and protected cohorts must be treated as already known; this inventory does not establish fresh confirmation eligibility."]}
    (OUT / "local_inventory.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "new_physical_hashes.json").write_text(json.dumps(physical_hashes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"canonical_rows": len(records), "sources": source_stats, "newly_hashed_images": len(physical_hashes), "cross_source_exact_hash_groups": len(cross_source_hashes)}, indent=2))


if __name__ == "__main__":
    main()
