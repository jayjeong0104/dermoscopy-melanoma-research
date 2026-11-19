**MILK10k image-overlap audit — November 7, 2026**

The user-approved bounded image audit is complete. All **5,240 MILK10k dermoscopy images** were checked against the available local image fingerprints. There were **zero exact byte matches**, but **352 candidate lesions had perceptual-hash similarities** to local images. Three internal equal-hash groups flagged six images, four additional to the local flags. The combined conservative quarantine therefore contains **356 lesions and their 356 paired clinical photographs**.

After combining this image screen with the earlier label screen, **4,666 histopathology-confirmed cases with resolvable melanoma/non-melanoma labels remain priorities for image-quality and grouping review**. They are not certified unique patients or training-ready cases. The model has not been retrained and no performance improvement is claimed.

This report supersedes the pending-download status in the preserved [initial dataset audit](ADDITIONAL_DERMOSCOPY_DATA_AUDIT_20261107.md). Original metadata, historical reports, the earlier approval rejection, and all model artifacts remain preserved. Explicit user approval is recorded separately; the download then succeeded through normal approval review.

| Image-screening result | Count |
|---|---:|
| Dermoscopy images decoded and checked | 5,240 |
| Exact matches to local SHA256 fingerprints | 0 |
| Candidate images with a local dHash distance ≤3 | 352 |
| Candidate/local similarity pairs | 5,329 |
| Internal exact-byte duplicate groups | 0 |
| Internal equal-dHash groups / affected images | 3 / 6 |
| Additional internally flagged images beyond local flags | 4 |
| Combined quarantined lesion pairs | 356 |
| Dermoscopy cases not flagged by these image screens | 4,884 |
| Not-flagged cases passing the histopathology/binary-label screen | 4,666 |

A dHash similarity is a **screening suspicion, not a confirmed duplicate**. Multiple local images may resemble one candidate, so 5,329 pairs do not mean 5,329 duplicate cases. The conservative quarantine does not establish that every excluded image actually overlaps. It avoids deciding eligibility from a questionable match. Internal equal-hash groups are likewise quarantined without claiming identical patients or lesions.

**Source and role coverage**

| Local source | MILK cases with a perceptual flag | Candidate/local pairs |
|---|---:|---:|
| BCN20000 | 19 | 34 |
| DERM12345 | 94 | 199 |
| HAM10000 | 151 | 477 |
| HIBA | 11 | 13 |
| SIIM-ISIC2020 | 260 | 4,606 |

Rows overlap and must not be summed into unique candidate counts. The role ledger includes flags against current fitting (141 candidates), selection (54), calibration (33), scored development (40), and protected internal test (99), plus HIBA (11). These are identity-screen results only: no protected predictions, outcome metrics, or displayed protected images were used. All roles receive the same conservative exclusion treatment.

The inventory has 69,715 source/image records: 69,369 have SHA256 and 66,663 have dHash. Missing dHash coverage includes 2,506 DERM records, 200 PH2 images and 346 HIBA clinical photographs. Missing SHA256 coverage is confined to those 346 HIBA clinical entries. Most local fingerprints were reused from recorded manifests; 2,706 local images had been freshly hashed in the preceding inventory audit. Consequently zero SHA matches means zero against the available recorded hashes, not an exhaustive proof of no possible overlap.

**Prioritized cases after label and image screening**

| Diagnosis | Remaining histopathology-labeled priorities |
|---|---:|
| Melanoma | 422 |
| Nevus | 582 |
| Benign keratinocytic lesion | 457 |
| BCC | 2,348 |
| AK/intraepidermal carcinoma | 267 |
| SCC/keratoacanthoma | 447 |
| Other explicitly non-melanoma diagnoses | 143 |
| **Total** | **4,666** |

The 422 melanoma cases contain 240 invasive, 170 in-situ and 12 metastatic melanomas. Thus **410 are primary invasive/in-situ cases**; metastatic cases must be reported separately and not presented as primary early-melanoma examples. Two additional clinically confirmed metastatic melanomas remain outside the histopathology-priority pool. Of all 4,884 image-screen survivors, 209 require stronger diagnosis verification and nine malignant collisions remain unassigned pending adjudication.

Prioritize the 582 nevi and 457 keratinocytic lookalikes alongside appropriate melanoma cases. Include relevant BCC/AK/SCC morphology with controlled exposure: adding all 2,348 BCC cases at unrestricted frequency would substantially change the class/source mixture. These are acquisition priorities, not a fitted sampling policy. Original detailed labels and auxiliary masks remain intact; non-melanoma cancers are never relabeled as benign.

Every decoded dermoscopy image is **600×450 pixels**. This establishes the archive's resolution distribution, not the adequacy of lesion context or pathology labels. No cropping, resizing experiment, image editing, classifier inference, or clinical label adjudication was performed. MILK still has no supplied patient IDs, and its per-row contributing institution is unavailable; grouping by lesion cannot substitute for patient grouping.

**Reproducibility and limitations**

The [official MILK10k archive](https://api.isic-archive.com/doi/milk10k/) downloaded as 361,486,216 bytes (344.7 MiB), under the predeclared 400,000,000-byte bound. ZIP SHA256: `47cfe0870997657429d3578e40d22900521a7e0194b1e03fa946bfc4a3e93b58`. The CC-BY-NC license and MILK study-team attribution are preserved in the ledgers. Images were processed directly from the archive; no bulk extraction occurred. Only dermoscopy pixels were decoded. Paired clinical images were excluded through lesion linkage but not independently pixel-audited.

The fixed perceptual recipe is EXIF transpose, grayscale, 9×8 LANCZOS resize, left-versus-right differences, and 64-bit row-major dHash. Radius ≤3 was set before execution. Its search is exhaustive within this hash radius; the hash itself can collide or miss re-encoding, crops, rotations, changed magnification and alternate views. Raw SHA256 cannot detect re-encoded copies. Internal screening used exact bytes and equal dHash only, not all internal near-hash distances. No complete duplicate-free or patient-independent claim follows.

The original audit took approximately 23.5 seconds after download, processing all 5,240 dermoscopy members with no decode failure. Archive image identifiers exactly matched the frozen 10,480-row paired metadata. Five prepared-auditor tests and nine post-image-finalizer tests passed. The independent image verifier passed 84,086 checks with no issues: it rehashed the archive and outputs, reconstructed all local similarity edges from saved fingerprints using a separate exhaustive Hamming-distance calculation, and verified whole-lesion propagation. The separate post-image finalizer preserves the original metadata outputs and conservatively combines local and internal flags.

PROVe-AI remains reserved: the earlier exclusion of 29 images from 21 SIIM-linked patients is unchanged. No new pixel audit was performed for PROVe-AI or the other candidate datasets. Its remaining 574 identifier-screened cases are still not certified independent confirmation data.

The next authorized training study, if requested, must retain the same clean control, matched budget/seeds, separated selection/calibration/scoring, protected cohorts, at least 95% scored melanoma sensitivity, and existing source-regression and improvement gates. The present audit does not authorize training or establish that additional data will improve specificity.

Current deliverables: MILK case ledger with explicit exclusion and priority flags (`artifacts/additional_data_20261107/milk10k_priority_cases_image_screened.csv`), all-candidate updated ledger (`artifacts/additional_data_20261107/candidate_priority_ledger_image_screened.csv`), image audit and provenance (`artifacts/additional_data_20261107/image_overlap/image_overlap_summary.json`), casewise similarity evidence (`artifacts/additional_data_20261107/image_overlap/local_image_overlap_edges.csv`), post-image selection summary (`artifacts/additional_data_20261107/image_screened_prioritization_summary.json`).

The subsequent [MILK diversity study](MILK_DIVERSITY_STUDY_20261107.md) reports the training outcome.
