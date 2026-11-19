"""Independent saved-hash verification; no image decode, model, or network.

Uses exhaustive vectorized Hamming distances, not the auditor's bucket index.
Reads ZIP container bytes for SHA and its central directory, never image pixels.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import sys
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
checks = 0
bound = {}


def verify(condition, message):
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bind(path):
    path = Path(path).resolve()
    value = sha(path)
    bound[str(path)] = value
    return value


def data(path):
    bind(path)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_rows(path):
    bind(path)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def values(row, field):
    return set(filter(None, row[field].split("|")))


def calculate():
    summary = data(HERE / "image_overlap_summary.json")
    verify(summary["status"] == "complete", "audit completion")
    for name, record in summary["inputs"].items():
        verify(bind(record["path"]) == record["sha256"], "input digest: " + name)
    for name, digest in summary["outputs_sha256"].items():
        verify(bind(HERE / name) == digest, "output digest: " + name)
    download = data(HERE / "download_provenance.json")
    archive_path = ROOT / "downloads" / "milk10k.zip"
    verify(bind(archive_path) == download["sha256"] == summary["download"]["sha256"], "archive SHA")
    verify(archive_path.stat().st_size == download["bytes"] < 400_000_000, "archive byte bound")
    verify(download["url"] == "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/milk10k.zip", "official origin")
    verify(summary["download"] == download, "download record identity")
    prepared = data(HERE / "prepared_status.json")
    for name, digest in prepared["software_and_record_sha256"].items():
        verify(bind(HERE / name) == digest, "checked software/record digest: " + name)
    verify(prepared["tests_passed"] == 5, "synthetic software check count")
    bind(HERE / "download_user_authorization.json")
    metadata = csv_rows(summary["inputs"]["metadata"]["path"])
    local = csv_rows(summary["inputs"]["canonical_identity_union"]["path"])
    images = csv_rows(HERE / "image_audit.csv")
    edges = csv_rows(HERE / "local_image_overlap_edges.csv")
    ledger = csv_rows(HERE / "whole_lesion_exclusion_ledger.csv")
    members = csv_rows(HERE / "archive_members.csv")
    meta = {r["isic_id"]: r for r in metadata}
    image_map = {r["isic_id"]: r for r in images}
    local_map = {(r["source"], r["image_id"]): r for r in local}
    verify(len(meta) == len(metadata) == len(ledger) == 10_480, "metadata/paired ledger counts")
    verify(len(images) == len(image_map) == 5_240, "unique image count")
    verify(set(image_map) == {k for k,v in meta.items() if v["image_type"] == "dermoscopic"}, "exact modality subset")
    verify(len({r["lesion_id"] for r in images}) == 5_240, "unique dermoscopy lesions")
    verify(set(Counter(r["lesion_id"] for r in metadata).values()) == {2}, "two images per lesion")
    verify(len(local_map) == len(local) == summary["local_coverage"]["rows"], "canonical identity uniqueness")
    verify(summary["decoded_dermoscopy_images"] == 5_240 and summary["clinical_images_decoded"] == 0 and summary["extracted_images"] == 0, "audit modality/extraction declaration")
    with zipfile.ZipFile(archive_path) as archive:
        central = {r.filename: r for r in archive.infolist()}
        verify(len(central) == len(members) <= 11_000, "archive directory count")
        verify({r["member"] for r in members} == set(central), "archive members coverage")
        for r in members:
            info = central[r["member"]]
            verify(int(r["compressed_bytes"]) == info.compress_size and int(r["uncompressed_bytes"]) == info.file_size and r["crc32"] == f"{info.CRC:08x}", "archive central metadata")
        for r in images:
            verify(r["zip_member"] in central and PurePosixPath(r["zip_member"]).stem == r["isic_id"], "image to archive member")
            verify(int(r["bytes"]) == central[r["zip_member"]].file_size <= 32_000_000, "image size binding")
            verify(r["lesion_id"] == meta[r["isic_id"]]["lesion_id"], "image lesion binding")
            verify(r["copyright_license"] == meta[r["isic_id"]]["copyright_license"] and r["attribution"] == meta[r["isic_id"]]["attribution"], "license preserved")
            verify(all(int(r[k]) > 0 for k in ("width", "height", "raw_width", "raw_height")), "dimensions positive")
    raw_index = defaultdict(set)
    hash_rows = defaultdict(set)
    for i, r in enumerate(local):
        for h in values(r, "sha256"):
            raw_index[h].add(i)
        for h in values(r, "dhash"):
            hash_rows[h].add(i)
    hashes = list(hash_rows)
    local_hash_values = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    expected = set()
    for r in images:
        exact_rows = raw_index.get(r["sha256"], set())
        distances = np.bitwise_count(local_hash_values ^ np.uint64(int(r["dhash"], 16)))
        near_rows = set()
        for hash_index in np.flatnonzero(distances <= 3):
            distance = int(distances[hash_index])
            for local_index in hash_rows[hashes[hash_index]]:
                loc = local[local_index]
                near_rows.add(local_index)
                expected.add((r["isic_id"], "suspected_dhash_le3", loc["source"], loc["image_id"], str(distance)))
        for i in exact_rows:
            loc = local[i]
            expected.add((r["isic_id"], "raw_sha256", loc["source"], loc["image_id"], ""))
        verify(int(r["exact_local_matches"]) == len(exact_rows) and int(r["near_local_matches"]) == len(near_rows), "independent per-image exhaustive match counts")
    observed = {(e["candidate_isic_id"], e["match_type"], e["local_source"], e["local_image_id"], e["hamming_distance"]) for e in edges}
    verify(len(observed) == len(edges), "no duplicate identity edges")
    verify(expected == observed, "exhaustive expected edges equal recorded edges")
    affected = defaultdict(set)
    for e in edges:
        loc = local_map[(e["local_source"], e["local_image_id"])]
        verify(e["candidate_lesion_id"] == image_map[e["candidate_isic_id"]]["lesion_id"], "edge candidate lesion")
        verify(all(e["local_"+field] == loc[field] for field in ("isic_id", "roles", "lesion_ids", "patient_ids", "sha256", "dhash")), "edge local identity/roles are unchanged")
        affected[e["candidate_lesion_id"]].add(e["match_type"])
    verify(len({r["isic_id"] for r in ledger}) == len(ledger) and {r["isic_id"] for r in ledger} == set(meta), "paired ledger identity set")
    for r in ledger:
        original = meta[r["isic_id"]]
        verify(all(r[field] == original[field] for field in ("lesion_id", "image_type", "copyright_license", "attribution")), "paired ledger metadata intact")
        verify(int(r["excluded_by_image_overlap_screen"]) == int(r["lesion_id"] in affected), "whole lesion exclusion exact")
        verify(values(r, "overlap_evidence") == affected.get(r["lesion_id"], set()), "whole lesion evidence exact")
    verify(summary["excluded_candidate_lesions"] == len(affected) and summary["excluded_candidate_images_including_clinical"] == 2 * len(affected), "summary exclusions")
    verify(summary["not_flagged_dermoscopy_images"] == 5_240 - len(affected), "summary not-flagged")
    rebuilt = {}
    for kind in ("raw_sha256", "suspected_dhash_le3"):
        subset = [e for e in edges if e["match_type"] == kind]
        record = {"pairs": len(subset), "candidate_images": len({e["candidate_isic_id"] for e in subset}),
                  "candidate_lesions": len({e["candidate_lesion_id"] for e in subset})}
        for dimension in ("source", "role"):
            groups = defaultdict(list)
            for e in subset:
                labels = [e["local_source"]] if dimension == "source" else e["local_roles"].split("|")
                for label in labels:
                    groups[label].append(e)
            record["by_"+dimension] = {label:{"pairs":len(rows), "candidate_images":len({e["candidate_isic_id"] for e in rows}),
                 "candidate_lesions":len({e["candidate_lesion_id"] for e in rows}), "local_images":len({(e["local_source"],e["local_image_id"]) for e in rows})}
                 for label,rows in groups.items()}
        rebuilt[kind] = record
    verify(rebuilt == summary["matches"], "all source/role summaries exact")
    coverage = {"rows":len(local), "with_sha256":sum(bool(r["sha256"]) for r in local), "with_dhash":sum(bool(r["dhash"]) for r in local),
        "missing_by_source":{s:{"sha256":sum(not r["sha256"] for r in local if r["source"] == s),
                               "dhash":sum(not r["dhash"] for r in local if r["source"] == s)} for s in {r["source"] for r in local}}}
    verify(coverage == summary["local_coverage"], "coverage limitations exact")
    internal = data(HERE / "candidate_internal_duplicate_groups.json")
    internal_images = set()
    for field, key in (("sha256", "raw_sha256_groups"), ("dhash", "equal_dhash_suspected_groups")):
        groups = defaultdict(list)
        for r in images:
            groups[r[field]].append(r["isic_id"])
        groups = {k:v for k,v in groups.items() if len(v)>1}
        verify(groups == internal[key], "internal groups exact: " + key)
        for group in groups.values():
            internal_images.update(group)
    protected_roles = {role: value for role,value in rebuilt["suspected_dhash_le3"]["by_role"].items()
                       if any(token in role for token in ("protected", "calibration", "scored", "model_selection"))}
    protected_images = {e["candidate_isic_id"] for e in edges if any(token in e["local_roles"] for token in ("protected", "calibration", "scored", "model_selection"))}
    internally_flagged_lesions = {image_map[i]["lesion_id"] for i in internal_images}
    return {"raw_sha256_pairs": rebuilt["raw_sha256"]["pairs"], "near_pairs": rebuilt["suspected_dhash_le3"]["pairs"],
            "locally_flagged_lesions":len(affected), "paired_images_excluded":2*len(affected), "protected_or_selection_linked_candidate_images":len(protected_images),
            "protected_or_selection_role_counts":protected_roles, "internal_equal_hash_images":len(internal_images),
            "internal_equal_hash_lesions":len(internally_flagged_lesions), "internal_additional_to_local_quarantine":len(internally_flagged_lesions-set(affected)),
            "local_coverage":coverage, "zip_sha256":download["sha256"],
            "limitations":["Saved candidate image hashes/dimensions verified against provenance and ZIP member metadata; pixels were not independently decoded again.",
                "All local overlap edges independently recomputed exhaustively from saved hashes; dHash is suspicion, not proof.",
                "No patient independence assertion; missing local hashes and unprocessed clinical image pixels remain limitations."]}


def main():
    output = HERE / "independent_image_verification.json"
    if output.exists():
        raise SystemExit("Existing independent verification is preserved")
    started = time.monotonic()
    bind(Path(__file__))
    result = {"status":"failed", "issues":[], "scope":"Saved-hash/metadata verification only, no image decoding/inference, protected outcomes, or downloads"}
    try:
        result["findings"] = calculate()
        for path,digest in list(bound.items()):
            verify(sha(path) == digest, "input remained immutable: " + path)
        result["status"] = "passed"
    except Exception as error:
        result["issues"].append({"type":type(error).__name__, "message":str(error)})
    result.update({"completed_at_utc":datetime.now(timezone.utc).isoformat(), "checks":checks,
                   "runtime_seconds":time.monotonic()-started, "inputs_sha256":bound,
                   "environment":{"python":sys.version,"numpy":np.__version__}})
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"status":result["status"],"checks":checks,"issues":result["issues"],"findings":result.get("findings",{})}, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
