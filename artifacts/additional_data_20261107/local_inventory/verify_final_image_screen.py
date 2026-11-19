"""Independent verification of the post-image report and merged metadata ledgers.

Reads saved fingerprints and metadata only. It does not decode images or import
the post-image finalizer, use model outputs, download data, or fit models.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/additional_data_20261107"
OUT = BASE / "final_image_screen_verification.json"
checks = 0
issues: list[str] = []
checked_hashes: dict[str, str] = {}


def check(ok, message):
    global checks
    checks += 1
    if not ok:
        issues.append(message)


def sha(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    checked_hashes[str(path.relative_to(ROOT))] = digest
    return digest


def read_json(path):
    path = Path(path)
    sha(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(name):
    path = BASE / name
    sha(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def index(data, fields):
    answer = {tuple(row[field] for field in fields): row for row in data}
    check(len(answer) == len(data), f"unique keys {fields}")
    return answer


def counts(data, field):
    return dict(Counter(row[field] for row in data))


def verify_bound_hash(path, expected):
    check(Path(path).is_file(), f"bound file exists: {path}")
    if Path(path).is_file():
        check(sha(path) == expected, f"bound hash matches: {path}")


def main():
    if OUT.exists():
        raise RuntimeError("Verification artifact already exists; preserve it and use a new attempt path")
    summary = read_json(BASE / "image_screened_prioritization_summary.json")
    image_summary = read_json(BASE / "image_overlap/image_overlap_summary.json")
    image_verifier = read_json(BASE / "image_overlap/independent_image_verification.json")
    old_verifier = read_json(BASE / "final_metadata_verification.json")
    report_provenance = read_json(BASE / "image_audit_report_provenance.json")
    for name, expected in report_provenance["files_sha256"].items():
        verify_bound_hash(ROOT / name, expected)
    check(summary["status"] == "complete", "post-image completion")
    check(image_verifier["status"] == "passed" and not image_verifier["issues"], "independent image verification passed")
    check(old_verifier["status"] == "passed" and not old_verifier["issues"], "historical metadata verification passed")
    # Bind previous independent checks and prove preserved historical outputs.
    for name, expected in old_verifier["checked_sha256"].items():
        verify_bound_hash(ROOT / name, expected)
    for category, parent in [("input_sha256", ROOT), ("code_sha256", ROOT), ("output_sha256", BASE)]:
        for name, expected in summary[category].items():
            verify_bound_hash(parent / name, expected)
    # Reuse the existing archive hash check; all smaller bound inputs are rehashed.
    for name, expected in image_verifier["inputs_sha256"].items():
        path = Path(name)
        if path.suffix == ".zip":
            check(path.is_file() and path.stat().st_size == image_summary["download"]["bytes"], "archive present with verified byte length")
            check(expected == image_summary["download"]["sha256"], "archive hash agrees across saved verifications")
        else:
            verify_bound_hash(path, expected)

    old = index(rows("candidate_priority_ledger.csv"), ("dataset", "isic_id"))
    merged = index(rows("candidate_priority_ledger_image_screened.csv"), ("dataset", "isic_id"))
    milk_output = index(rows("milk10k_priority_cases_image_screened.csv"), ("dataset", "isic_id"))
    labels = index(rows("label_screening_ledger.csv"), ("dataset", "isic_id"))
    images = index(rows("image_overlap/image_audit.csv"), ("isic_id",))
    metadata = rows("metadata/milk10k.csv")
    metadata_derm = {r["isic_id"]: r for r in metadata if r["image_type"] == "dermoscopic"}
    edges = rows("image_overlap/local_image_overlap_edges.csv")
    groups = read_json(BASE / "image_overlap/candidate_internal_duplicate_groups.json")
    local = index(rows("local_inventory/canonical_identity_union.csv"), ("source", "image_id"))
    local_shas = {h for r in local.values() for h in r["sha256"].split("|") if h}
    check(not any(r["sha256"] in local_shas for r in images.values()), "no exact byte hash equality against recorded local hashes")
    check(set(old) == set(merged) == set(labels), "all candidate records retained exactly")
    check(len(old) == 9127, "candidate record total")
    milk = {key: row for key, row in merged.items() if key[0] == "milk10k"}
    check(milk_output == milk, "MILK subset equals all-candidate ledger")
    check({key[1] for key in milk} == set(metadata_derm) == {key[0] for key in images}, "exact MILK image universe")
    check(len(milk) == 5240, "MILK dermoscopy total")
    check(len(metadata) == 10480, "paired official metadata total")

    reconstructed_groups = {}
    for hash_field, group_field in [("sha256", "raw_sha256_groups"), ("dhash", "equal_dhash_suspected_groups")]:
        by_hash = defaultdict(list)
        for row in images.values():
            by_hash[row[hash_field]].append(row["isic_id"])
        reconstructed_groups[group_field] = {h: sorted(ids) for h, ids in by_hash.items() if len(ids) > 1}
        check(reconstructed_groups[group_field] == {h: sorted(ids) for h, ids in groups[group_field].items()}, f"internal groups {hash_field}")
    internal_ids = {id_ for group in reconstructed_groups.values() for ids in group.values() for id_ in ids}
    local_ids = {row["candidate_isic_id"] for row in edges}
    excluded_ids = local_ids | internal_ids
    check(len(local_ids) == 352 and len(edges) == 5329, "local perceptual counts")
    check(len(internal_ids) == 6 and len(internal_ids & local_ids) == 2, "internal overlap counts")
    check(len(excluded_ids) == 356, "combined quarantine union")
    check(len({metadata_derm[i]["lesion_id"] for i in excluded_ids}) == 356, "combined lesion quarantine count")
    paired_excluded = [r for r in metadata if r["lesion_id"] in {metadata_derm[i]["lesion_id"] for i in excluded_ids}]
    check(Counter(r["image_type"] for r in paired_excluded) == {"dermoscopic": 356, "clinical: close-up": 356}, "whole lesion clinical propagation")
    edge_count = Counter(row["candidate_isic_id"] for row in edges)
    source_edges = defaultdict(list)
    role_edges = defaultdict(list)
    for edge in edges:
        img = images[(edge["candidate_isic_id"],)]
        native = local[(edge["local_source"], edge["local_image_id"])]
        check(edge["candidate_lesion_id"] == img["lesion_id"], "edge candidate lesion")
        check(edge["local_dhash"] in native["dhash"].split("|"), "edge local recorded hash")
        check(edge["local_roles"] == native["roles"], "edge all local roles retained")
        check((int(img["dhash"], 16) ^ int(edge["local_dhash"], 16)).bit_count() == int(edge["hamming_distance"]) <= 3, "edge perceptual distance")
        check(edge["match_type"] == "suspected_dhash_le3", "edge suspicion interpretation")
        source_edges[edge["local_source"]].append(edge)
        for role in edge["local_roles"].split("|"):
            role_edges[role].append(edge)
    for by_field, expected, dictionary in [("by_source", image_summary["matches"]["suspected_dhash_le3"]["by_source"], source_edges), ("by_role", image_summary["matches"]["suspected_dhash_le3"]["by_role"], role_edges)]:
        check(set(expected) == set(dictionary), f"summary {by_field} keys")
        for key, relevant in dictionary.items():
            actual = {"pairs": len(relevant), "candidate_images": len({r["candidate_isic_id"] for r in relevant}), "candidate_lesions": len({r["candidate_lesion_id"] for r in relevant}), "local_images": len({(r["local_source"], r["local_image_id"]) for r in relevant})}
            check(actual == expected[key], f"summary {by_field} {key}")

    changed_fields = {"next_action", "image_overlap_audit_status", "byte_overlap_status", "resolution_status"}
    for key, row in merged.items():
        original = old[key]
        allowed_changes = changed_fields if key[0] == "milk10k" else set()
        check(all(row[field] == value for field, value in original.items() if field not in allowed_changes), f"original metadata/dispositions preserved {key}")
        check(row["metadata_screen_next_action"] == original["next_action"], f"old next action retained {key}")
        check(row["training_ready"] == "False" and row["fresh_independence_certified"] == "False", f"no eligibility overclaim {key}")
        if key[0] != "milk10k":
            check(row["image_screening_result"] == "not_run_for_this_dataset" and not row["image_screened_excluded"] and not row["image_screened_priority"], f"other candidate image screen untouched {key}")
            continue
        id_ = key[1]
        img = images[(id_,)]
        source = metadata_derm[id_]
        expected_priority = source["diagnosis_confirm_type"] == "histopathology" and labels[key]["label_screening"] in {"explicit_melanoma", "explicit_non_melanoma"} and id_ not in excluded_ids
        check(row["image_screened_excluded"] == str(id_ in excluded_ids), f"quarantine per-image {id_}")
        check(row["image_screened_priority"] == str(expected_priority), f"priority from independent label/image intersection {id_}")
        reasons = set(filter(None, row["image_screened_exclusion_reasons"].split("|")))
        expected_reasons = ({"local_suspected_dhash_le3"} if id_ in local_ids else set()) | ({"internal_equal_dhash_suspected"} if id_ in internal_ids else set())
        check(reasons == expected_reasons, f"explicit quarantine reasons {id_}")
        check(all(row["image_screened_" + f] == img[f] for f in ["width", "height", "raw_width", "raw_height", "bytes", "sha256", "dhash"]), f"saved image evidence propagated {id_}")
        check(int(img["near_local_matches"]) == edge_count[id_] and int(img["exact_local_matches"]) == 0, f"case match counts {id_}")
        check(img["width"] == "600" and img["height"] == "450", f"decoded resolution {id_}")
        check(row["image_overlap_audit_status"] == "complete_bounded_identity_screen_only", f"image audit status {id_}")
    priority = [r for r in milk.values() if r["image_screened_priority"] == "True"]
    survivors = [r for r in milk.values() if r["image_screened_excluded"] == "False"]
    check(len(priority) == 4666 and len(survivors) == 4884, "priority and survivor totals")
    expected_classes = {"MEL": 422, "NV": 582, "BKL": 457, "BCC": 2348, "AKIEC": 267, "SCCKA": 447, "BEN_OTH": 33, "DF": 31, "INF": 42, "VASC": 37}
    check(counts(priority, "source_class") == expected_classes, "remaining class counts")
    subtype = counts([r for r in priority if r["source_class"] == "MEL"], "diagnosis_full")
    check(subtype == {"Melanoma Invasive": 240, "Melanoma in situ": 170, "Melanoma metastasis": 12}, "melanoma subtype counts")
    clinical = [r for r in survivors if r["diagnosis_confirm_type"] != "histopathology"]
    unresolved = [r for r in survivors if not r["proposed_binary_target"]]
    check(len(clinical) == 209 and len(unresolved) == 9, "remaining clinical and unresolved counts")
    check(len([r for r in clinical if r["diagnosis_full"] == "Melanoma metastasis"]) == 2, "remaining clinical metastases")
    check(summary["milk10k"]["final_priority_intersection"]["source_class_counts"] == expected_classes, "post-image class summary")
    check(summary["milk10k"]["final_priority_intersection"]["melanoma_subtype_counts"] == subtype, "post-image subtype summary")
    check(summary["milk10k"]["final_priority_intersection"]["images"] == len(priority), "post-image priority summary")
    check(summary["milk10k"]["all_image_screen_excluded"]["images"] == len(excluded_ids), "post-image exclusion summary")
    check(summary["milk10k"]["not_flagged_by_image_screen_before_label_filter"]["images"] == len(survivors), "post-image survivor summary")
    for flag in ["training_ready", "patient_independence_certified", "training_started", "released_model_changed"]:
        check(summary[flag] is False, f"summary boundary {flag}")
    prove = [r for k, r in merged.items() if k[0] == "prove_ai"]
    prove_excluded = [r for r in prove if r["next_action"] == "exclude_known_local_patient_lesion_or_image_link"]
    check(len(prove) == 603 and len(prove_excluded) == 29, "PROVe exclusion preserved")
    check(len({r["global_patient_ids"] for r in prove_excluded}) == 21, "PROVe all 21 linked patients excluded")

    report_path = ROOT / "MILK10K_IMAGE_OVERLAP_AUDIT_20261107.md"
    sha(report_path)
    report = report_path.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(<([^>]+)>\)", report):
        check(Path(target).is_file(), f"report local link exists {target}")
    for required in ["4,666", "4,884", "356", "352", "5,329", "422", "582", "457", "2,348", "267", "447", "143", "240", "170", "12", "209", "not certified unique patients or training-ready", "screening suspicion, not a confirmed duplicate", "no supplied patient IDs", "no performance improvement is claimed", image_summary["download"]["sha256"]]:
        check(required in report, f"report claim/boundary {required}")
    result = {
        "status": "passed" if not issues else "failed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_performed": checks,
        "issues": issues,
        "scope": "Independent saved-metadata/fingerprint/report intersection; no image decoding, downloads, model inference, protected outcomes, or training",
        "findings": {"candidate_records": len(merged), "milk_dermoscopy_images": len(milk), "local_flagged": len(local_ids), "internal_flagged": len(internal_ids), "local_internal_intersection": len(local_ids & internal_ids), "combined_quarantined_lesions": len(excluded_ids), "paired_clinical_excluded": 356, "remaining_cases": len(survivors), "histopathology_binary_priorities": len(priority), "priority_source_class_counts": expected_classes, "priority_melanoma_subtype_counts": subtype, "clinical_verification_required_remaining": len(clinical), "unresolved_collision_remaining": len(unresolved), "PROVe_excluded_images": len(prove_excluded), "PROVe_excluded_patients": 21, "non_MILK_original_fields_preserved": True},
        "checked_sha256": checked_hashes,
        "verification_code_sha256": sha(Path(__file__)),
        "limitations": ["Uses the existing independent image verification for exhaustive saved-hash search and archive SHA verification; this checker does not decode images or rehash the 345 MiB archive.", "Equal/near perceptual hashes are suspicions, not proof; missing local fingerprints and MILK patient IDs prevent independence certification.", "Official label fields and taxonomy preservation are checked, without clinical label adjudication.", "Historical metadata/report outputs remain unchanged; the new report explicitly supersedes their earlier pending image-audit status.", "No model-performance gain or training eligibility is established by this verification."]
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": checks, "issues": issues[:30], "output": str(OUT), "output_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}, ensure_ascii=True))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
