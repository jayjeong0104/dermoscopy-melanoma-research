"""Bounded, non-inference MILK10k byte/perceptual identity audit.

No image is extracted to disk. Only the 5,240 metadata-designated dermoscopic
images are decoded. Local images and protected outcomes are never opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import ssl
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile

from PIL import Image, ImageOps, __version__ as pillow_version

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
URL = "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/milk10k.zip"
ZIP = ROOT / "downloads" / "milk10k.zip"
MAX_ARCHIVE_BYTES = 400_000_000
MAX_FILES = 11_000
MAX_IMAGE_BYTES = 32_000_000
EXPECTED_IMAGES = 10_480
EXPECTED_DERMOSCOPY = 5_240
THRESHOLD = 3


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def bounded_download():
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    record_path = OUT / "download_provenance.json"
    if ZIP.exists():
        if not record_path.exists():
            raise ValueError("Existing ZIP has no audit download provenance; refusing to assume origin")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["url"] != URL or record["bytes"] != ZIP.stat().st_size or record["sha256"] != sha256_file(ZIP):
            raise ValueError("Existing ZIP no longer matches recorded official download")
        if ZIP.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("Existing ZIP exceeds bound")
        return record
    partial = ZIP.with_suffix(".zip.part")
    if partial.exists():
        raise ValueError("Partial download exists; retain for review instead of overwriting")
    started = now()
    digest, size = hashlib.sha256(), 0
    request = Request(URL, headers={"User-Agent": "SkinCancerResearch-BoundedIdentityAudit/1.0"})
    with urlopen(request, timeout=90, context=ssl.create_default_context()) as response:
        if urlparse(response.url).scheme != "https" or urlparse(response.url).hostname != "isic-archive.s3.amazonaws.com":
            raise ValueError("Unexpected download origin/redirect")
        length = response.headers.get("Content-Length")
        if length and int(length) > MAX_ARCHIVE_BYTES:
            raise ValueError("Official archive exceeds the authorized 400 MB bound")
        headers = {k: response.headers.get(k) for k in ("Content-Length", "Content-Type", "ETag", "Last-Modified")}
        with partial.open("xb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_ARCHIVE_BYTES:
                    raise ValueError("Streaming archive exceeded authorized byte bound")
                handle.write(chunk)
                digest.update(chunk)
        if length and int(length) != size:
            raise ValueError("Incomplete HTTP body")
    record = {"url": URL, "started_at_utc": started, "completed_at_utc": now(), "bytes": size,
              "sha256": digest.hexdigest(), "http_headers": headers, "archive_byte_bound": MAX_ARCHIVE_BYTES,
              "license": "CC-BY-NC; MILK study team; source metadata retained unchanged",
              "doi": "10.34970/648456", "extracted_images": 0}
    partial.rename(ZIP)
    json_write(record_path, record)
    return record


def difference_hash_image(image):
    # Exact algorithm in prepare_combined_dataset.py:213; caller applies EXIF.
    grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(grayscale.getdata())
    bits = []
    for row in range(8):
        offset = row * 9
        bits.extend(pixels[offset + col] > pixels[offset + col + 1] for col in range(8))
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def validate_members(infos):
    if len(infos) > MAX_FILES:
        raise ValueError("Too many archive members")
    names = set()
    image_members = {}
    for info in infos:
        p = PurePosixPath(info.filename)
        if info.filename in names or p.is_absolute() or ".." in p.parts or "\\" in info.filename:
            raise ValueError("Duplicate or unsafe archive member name")
        names.add(info.filename)
        if info.flag_bits & 1:
            raise ValueError("Encrypted archive member")
        if info.is_dir():
            continue
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if p.stem in image_members:
                raise ValueError("Duplicate image ID inside archive")
            if info.file_size > MAX_IMAGE_BYTES:
                raise ValueError("Image exceeds per-member decoding bound")
            image_members[p.stem] = info
    return image_members


class NearIndex:
    """Exact radius-3 lookup using four disjoint 16-bit blocks.

    Any 64-bit pair differing in <=3 bits must have at least one equal block.
    Final Hamming test prevents bucket collisions from becoming matches.
    """
    def __init__(self, hashes):
        self.hashes = hashes
        self.blocks = [defaultdict(list) for _ in range(4)]
        for key, value in hashes.items():
            for block in range(4):
                self.blocks[block][(value >> (16 * block)) & 0xffff].append(key)

    def query(self, value):
        keys = set()
        for block in range(4):
            keys.update(self.blocks[block].get((value >> (16 * block)) & 0xffff, ()))
        return sorted((key, (value ^ self.hashes[key]).bit_count()) for key in keys
                      if (value ^ self.hashes[key]).bit_count() <= THRESHOLD)


def set_values(row, field):
    return sorted(set(filter(None, row.get(field, "").split("|"))))


def exclusion_rows(metadata, affected):
    return [{"isic_id": r["isic_id"], "lesion_id": r["lesion_id"], "image_type": r["image_type"],
             "excluded_by_image_overlap_screen": int(r["lesion_id"] in affected),
             "overlap_evidence": "|".join(sorted(affected.get(r["lesion_id"], set()))),
             "copyright_license": r["copyright_license"], "attribution": r["attribution"]}
            for r in metadata]


def summarize_matches(edges):
    result = {}
    for kind in ("raw_sha256", "suspected_dhash_le3"):
        subset = [e for e in edges if e["match_type"] == kind]
        groups = {}
        for dimension in ("source", "role"):
            buckets = defaultdict(list)
            for edge in subset:
                keys = [edge["local_source"]] if dimension == "source" else edge["local_roles"].split("|")
                for key in keys:
                    buckets[key].append(edge)
            groups["by_" + dimension] = {key: {"pairs": len(rows),
                "candidate_images": len({r["candidate_isic_id"] for r in rows}),
                "candidate_lesions": len({r["candidate_lesion_id"] for r in rows}),
                "local_images": len({(r["local_source"], r["local_image_id"]) for r in rows})}
                for key, rows in sorted(buckets.items())}
        result[kind] = {"pairs": len(subset), "candidate_images": len({r["candidate_isic_id"] for r in subset}),
                        "candidate_lesions": len({r["candidate_lesion_id"] for r in subset}), **groups}
    return result


def audit():
    started, tick = now(), time.monotonic()
    inputs = {"metadata": ROOT / "metadata" / "milk10k.csv",
              "canonical_identity_union": ROOT / "local_inventory" / "canonical_identity_union.csv",
              "inventory_provenance": ROOT / "local_inventory" / "local_inventory.json",
              "metadata_provenance": ROOT / "metadata_provenance.json",
              "reference_dhash_source": ROOT.parents[1] / "prepare_combined_dataset.py",
              "audit_script": Path(__file__).resolve()}
    bindings = {key: {"path": str(path), "sha256": sha256_file(path)} for key, path in inputs.items()}
    download = bounded_download()
    metadata = read_csv(inputs["metadata"])
    derm = [r for r in metadata if r["image_type"] == "dermoscopic"]
    if len(metadata) != EXPECTED_IMAGES or len(derm) != EXPECTED_DERMOSCOPY:
        raise ValueError("Unexpected metadata count/modality")
    if len({r["isic_id"] for r in metadata}) != EXPECTED_IMAGES or len({r["lesion_id"] for r in derm}) != EXPECTED_DERMOSCOPY:
        raise ValueError("Metadata image/dermoscopic lesion identity is not unique")
    lesion_counts = Counter(r["lesion_id"] for r in metadata)
    if set(lesion_counts.values()) != {2} or any(not r["lesion_id"] for r in metadata):
        raise ValueError("Expected one paired clinical image per dermoscopic lesion")
    local = read_csv(inputs["canonical_identity_union"])
    local_keys = [(r["source"], r["image_id"]) for r in local]
    if len(local_keys) != len(set(local_keys)):
        raise ValueError("Canonical local identities must be unique")
    raw_index, dhash_values, dhash_to_rows = defaultdict(list), {}, defaultdict(list)
    for i, row in enumerate(local):
        for raw in set_values(row, "sha256"):
            if len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw):
                raise ValueError("Invalid local SHA256")
            raw_index[raw].append(i)
        for dhash in set_values(row, "dhash"):
            if len(dhash) != 16 or any(c not in "0123456789abcdef" for c in dhash):
                raise ValueError("Invalid local dHash")
            dhash_values[dhash] = int(dhash, 16)
            dhash_to_rows[dhash].append(i)
    near = NearIndex(dhash_values)
    identities, edges, affected = [], [], defaultdict(set)
    with zipfile.ZipFile(ZIP) as archive:
        infos = archive.infolist()
        members = validate_members(infos)
        if set(members) != {r["isic_id"] for r in metadata}:
            raise ValueError("Archive image identifiers differ from frozen 10,480-row metadata")
        write_csv(OUT / "archive_members.csv", [{"member": x.filename, "compressed_bytes": x.compress_size,
                  "uncompressed_bytes": x.file_size, "crc32": f"{x.CRC:08x}", "is_directory": int(x.is_dir())}
                  for x in infos], ["member", "compressed_bytes", "uncompressed_bytes", "crc32", "is_directory"])
        for n, row in enumerate(sorted(derm, key=lambda r: r["isic_id"]), 1):
            member = members[row["isic_id"]]
            data = archive.read(member)  # zipfile verifies member CRC; never extracts.
            if len(data) != member.file_size or len(data) > MAX_IMAGE_BYTES:
                raise ValueError("Unbounded/incomplete image member")
            raw = hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as original:
                raw_width, raw_height = original.size
                image = ImageOps.exif_transpose(original)
                image.load()
                width, height = image.size
                dhash = difference_hash_image(image)
            identity = {"isic_id": row["isic_id"], "lesion_id": row["lesion_id"], "zip_member": member.filename,
                "sha256": raw, "dhash": dhash, "raw_width": raw_width, "raw_height": raw_height,
                "width": width, "height": height, "bytes": len(data),
                "copyright_license": row["copyright_license"], "attribution": row["attribution"]}
            hits = [("raw_sha256", i, "") for i in raw_index.get(raw, ())]
            for matched_hash, distance in near.query(int(dhash, 16)):
                hits.extend(("suspected_dhash_le3", i, distance) for i in dhash_to_rows[matched_hash])
            for kind, i, distance in hits:
                loc = local[i]
                edges.append({"candidate_isic_id": row["isic_id"], "candidate_lesion_id": row["lesion_id"],
                    "match_type": kind, "hamming_distance": distance, "local_source": loc["source"],
                    "local_image_id": loc["image_id"], "local_isic_id": loc["isic_id"],
                    "local_roles": loc["roles"], "local_lesion_ids": loc["lesion_ids"],
                    "local_patient_ids": loc["patient_ids"], "local_sha256": loc["sha256"],
                    "local_dhash": loc["dhash"]})
                affected[row["lesion_id"]].add(kind)
            identity["exact_local_matches"] = len({i for kind, i, _ in hits if kind == "raw_sha256"})
            identity["near_local_matches"] = len({i for kind, i, _ in hits if kind == "suspected_dhash_le3"})
            identities.append(identity)
            if n % 500 == 0:
                print(json.dumps({"processed_dermoscopy": n, "local_overlap_edges": len(edges), "seconds": round(time.monotonic()-tick, 1)}), flush=True)
    write_csv(OUT / "image_audit.csv", identities, list(identities[0]))
    edge_fields = ["candidate_isic_id", "candidate_lesion_id", "match_type", "hamming_distance", "local_source",
                   "local_image_id", "local_isic_id", "local_roles", "local_lesion_ids", "local_patient_ids", "local_sha256", "local_dhash"]
    write_csv(OUT / "local_image_overlap_edges.csv", edges, edge_fields)
    exclusions = exclusion_rows(metadata, affected)
    write_csv(OUT / "whole_lesion_exclusion_ledger.csv", exclusions, list(exclusions[0]))
    internal_sha, internal_dhash = defaultdict(list), defaultdict(list)
    for row in identities:
        internal_sha[row["sha256"]].append(row["isic_id"])
        internal_dhash[row["dhash"]].append(row["isic_id"])
    internal = {"raw_sha256_groups": {k:v for k,v in internal_sha.items() if len(v)>1},
                "equal_dhash_suspected_groups": {k:v for k,v in internal_dhash.items() if len(v)>1},
                "note": "Internal equal dHash is suspicion only. Clinical paired images were not decoded."}
    json_write(OUT / "candidate_internal_duplicate_groups.json", internal)
    for key, path in inputs.items():
        if sha256_file(path) != bindings[key]["sha256"]:
            raise ValueError("Audit input changed during run: " + key)
    output_names = ["archive_members.csv", "image_audit.csv", "local_image_overlap_edges.csv",
                    "whole_lesion_exclusion_ledger.csv", "candidate_internal_duplicate_groups.json", "download_provenance.json"]
    result = {"status": "complete", "started_at_utc": started, "completed_at_utc": now(),
        "runtime_seconds": time.monotonic()-tick, "scope": "Image identity only, no training/inference/protected outcome reads or image display",
        "download": download, "inputs": bindings,
        "environment": {"python": sys.version, "platform": platform.platform(), "pillow": pillow_version},
        "policy": {"maximum_archive_bytes": MAX_ARCHIVE_BYTES, "maximum_members": MAX_FILES,
                   "maximum_decoded_member_bytes": MAX_IMAGE_BYTES, "only_modality": "dermoscopic",
                   "expected_decoded_images": EXPECTED_DERMOSCOPY, "hamming_threshold": THRESHOLD,
                   "dhash_recipe": "EXIF transpose; grayscale L; Pillow LANCZOS 9x8; left>right; row-major MSB first 64-bit",
                   "near_hash_interpretation": "Suspected overlap, not proof of same image/lesion; conservatively exclude whole candidate lesion pending review",
                   "exclusion": "Any local-role SHA match or dHash suspicion excludes both candidate images in that lesion; no protected images viewed"},
        "decoded_dermoscopy_images": len(identities), "clinical_images_decoded": 0, "extracted_images": 0,
        "local_coverage": {"rows": len(local), "with_sha256": sum(bool(r["sha256"]) for r in local),
            "with_dhash": sum(bool(r["dhash"]) for r in local),
            "missing_by_source": {source: {"sha256":sum(not r["sha256"] for r in local if r["source"]==source),
                                           "dhash":sum(not r["dhash"] for r in local if r["source"]==source)}
                                  for source in sorted({r["source"] for r in local})}},
        "matches": summarize_matches(edges), "excluded_candidate_lesions": len(affected),
        "excluded_candidate_images_including_clinical": sum(r["excluded_by_image_overlap_screen"] for r in exclusions),
        "not_flagged_dermoscopy_images": EXPECTED_DERMOSCOPY-len(affected),
        "limitations": ["Missing local hashes leave untested rows; no complete absence-of-overlap claim.",
                        "Raw-byte hashes do not detect re-encoding; dHash is incomplete and can collide.",
                        "No decoded-pixel exact hash or patient re-identification was attempted.",
                        "MILK metadata lack patient IDs, so no complete patient independence claim.",
                        "Image overlap screening does not supersede metadata/label eligibility or establish independent confirmation.",
                        "Clinical paired images were not decoded or separately compared."],
        "outputs_sha256": {name: sha256_file(OUT/name) for name in output_names}}
    json_write(OUT / "image_overlap_summary.json", result)
    print(json.dumps({"status": "complete", "summary": str(OUT/"image_overlap_summary.json"),
                      "matches": {k: {n:v for n,v in val.items() if n in {"pairs","candidate_images","candidate_lesions"}}
                                  for k,val in result["matches"].items()}, "excluded_candidate_lesions": len(affected)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "image_overlap_summary.json").exists():
        raise SystemExit("Completed audit exists; do not overwrite")
    try:
        if args.download_only:
            print(json.dumps(bounded_download(), indent=2), flush=True)
        else:
            audit()
    except Exception as error:
        json_write(OUT / ("failure_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"),
                   {"status": "failed", "at_utc": now(), "type": type(error).__name__, "message": str(error),
                    "no_complete_overlap_claim": True})
        raise


if __name__ == "__main__":
    main()
