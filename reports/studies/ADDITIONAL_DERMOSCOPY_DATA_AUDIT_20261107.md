**Additional dermoscopy data audit — November 7, 2026**

The strongest immediately auditable acquisition candidate is a carefully screened **MILK10k dermoscopy subset**. It addresses the fitting-only BCN error categories: nevi (496 false positives), BCC (294), benign keratoses (138), AK (79), and SCC (53). These historical OOF counts motivate data acquisition; they do not establish that adding these data improves the current model. Non-melanoma includes other cancers.

Completed work: downloaded and SHA256-bound 11 official metadata tables, audited labels for 9,127 dermoscopy records across five candidate collections, and compared identifiers with 69,715 local source/image records. No training, model inference, threshold tuning, protected outcome analysis, or released-model change occurred. This first-stage audit covered metadata. The subsequent [MILK10k image audit](MILK10K_IMAGE_OVERLAP_AUDIT_20261107.md) reports the byte-level checks. Image-level duplicate clearance was incomplete at this stage.

| Priority / role | Candidate | Evidence and decision |
|---|---|---|
| 1 — acquisition priority | [MILK10k](https://api.isic-archive.com/doi/milk10k/) | 5,240 dermoscopy images from 5,240 recorded lesions, plus paired clinical photographs that are excluded from this modality. Broad relevant diagnosis mixture. Our metadata screen yields 5,007 histopathology-labeled, binary-resolvable cases for image/identity review; 224 need stronger diagnosis verification and 9 malignant collisions need adjudication. CC-BY-NC. Patient IDs and per-row contributing center are absent. |
| 2 — investigate access | [MRA-MIDAS](https://aimi.stanford.edu/datasets/mra-midas-Multimodal-Image-Dataset-for-AI-based-Skin-Cancer) | Prospective, clinician-acquired dermoscopy with patient-level clinical information and pathology review. Strong candidate for diversity or a separately reserved confirmation cohort. The public release comprises consenting Stanford cases; paper totals spanning two centers are not verified download counts. Dataset-specific access terms, downloadable counts, identities and overlap remain unaudited. Intermediate melanocytic tumors need a separate eligibility rule. |
| Supplement — targeted keratosis | [Clonal SK, collection 534](https://api.isic-archive.com/collections/534/) | All 150 metadata rows are histopathology-confirmed clonal seborrheic keratosis, dermoscopic, CC-BY. No known local ID matches, but no patient or lesion identifiers at all. Useful BKL acquisition target after image/group audit; do not use a negatives-only source as the sole diversity intervention. |
| Reserve, not proposed training | [PROVe-AI](https://api.isic-archive.com/doi/prove-ai/) | 603 dermoscopy cases, 435 recorded patients, all histopathology, CC0. **29 images from 21 patients are already linked to local SIIM training; 11 share lesion IDs.** Exclude whole linked patients. The remaining 574 images/414 patients are only identifier-screened, not certified independent. |
| Lower priority / gated access | [Derm7pt](https://derm.cs.sfu.ca/Download.html) | Author paper: 1,011 cases, including 252 melanoma, 575 nevi, 42 BCC and 45 seborrheic keratoses. Modest relevant diversity; patient grouping and universal pathology not verified. Official archive requires a password-request form. Dataset license is CC BY-NC-ND 4.0; the Python code's different license must not be substituted. No casewise overlap audit was possible. |
| Lower priority | [MCR-SL](https://zenodo.org/records/17056062) | Published 1,352 dermoscopy images represent 240 lesions/60 subjects; mixed clinical/pathology verification, only 29 excised lesions. Promising grouping but limited independent cases and label certainty. Metadata are bundled with a larger archive; not downloaded or cleared in this audit. |

The official MILK collection describes five contributing institutions and some previously archived images. Downloaded DOI/challenge metadata expose ISIC IDs and lesion IDs but no separate legacy-ID crosswalk. Their parsed identifiers, ground truth, supplemental diagnoses and model-input values agree across the two snapshots. That agreement is not proof against renamed images or cross-dataset patients. The [official collection](https://api.isic-archive.com/collections/425/) lists zero specified patients. Its 479-lesion benchmark has withheld labels and is not a locally scoreable confirmation cohort.

**MILK10k case priorities, before image-overlap clearance**

| Source diagnosis | All recorded lesions | Histopathology | Proposed priority |
|---|---:|---:|---|
| Melanoma | 450 | 448 | Preserve sensitivity: include appropriate new melanomas alongside added negatives |
| Nevus | 746 | 636 | First specificity target, including difficult nevus variants |
| Benign keratinocytic lesion | 544 | 496 | First specificity target, including seborrheic and lichenoid keratoses |
| BCC | 2,522 | 2,520 | Relevant, but cap its sampling exposure so it does not dominate |
| AK/intraepidermal carcinoma | 303 | 278 | Include with explicit diagnosis harmonization |
| SCC/keratoacanthoma | 473 | 473 | Include as non-melanoma; retain the cancer diagnosis |
| Other binary-resolvable diagnoses | 193 | 156 | Secondary diversity; mask unavailable auxiliary classes |
| Unspecified malignant collisions | 9 | 9 | Quarantine until tumor components resolve melanoma status |

These are our counts from downloaded official metadata, not inferred numbers of new patients. The 450 melanomas include 255 invasive, 181 in situ and 14 metastatic cases. Twelve metastatic cases have histopathology; two have clinical confirmation only. Metastases remain melanoma-positive but must not be presented as primary early-melanoma examples. All 436 primary in-situ/invasive cases have histopathology in these tables. Eight dermoscopy images are marked altered and need quality review. The supplied skin-tone scale is not Fitzpatrick; only six dermoscopy cases are in its darkest category, so this collection does not establish broad skin-tone coverage. Image resolution and lesion context still require the pending image audit.

**Label safeguards**

Binary targets use explicit melanoma diagnoses, not generic malignancy. BCC, AK and SCC are non-melanoma, not “benign.” Ambiguous malignant collisions are unassigned. Auxiliary diagnoses outside the supported eight classes remain UNKNOWN with mask 0. Proposed SCC-in-situ→AK follows historical HAM AKIEC handling, but BCN class harmonization remains unverified; original granular labels are preserved.

PROVe-AI contains 28 indeterminate melanocytic proliferations and four malignant collisions with unspecified components. Our screening quarantines these 32 rather than silently converting them to negatives. After whole-patient SIIM exclusions, the reserve has 87 explicit melanomas, 456 explicit non-melanomas and 31 unresolved cases. This is an eligibility proposal, not the original published PROVe-AI endpoint. Any future evaluation must preregister its inclusion policy, report exclusions/coverage, freeze the model and threshold, and establish image/patient eligibility first. No model has been evaluated on this reserve during this task.

MEL-SELF collection 485 was also audited: 3,008 dermoscopy images correspond to 837 lesions/246 patients. Only six images from four lesions/three patients carry melanoma diagnoses; three of those lesion groups contain conflicting melanoma/non-melanoma labels across timepoints (12 images quarantined). Most labels are single-image expert consensus, 281 confirmation fields are missing, and only one image is marked histopathology. Patient-performed teledermoscopy also differs from the clinician target. This is a weaker next training candidate. [Official trial](https://www.sydney.edu.au/medicine-health/our-research/research-centres/melself-project.html).

The 126-image BCC subtype collection 487 has histopathology and CC0 labels, but 116 images lack lesion IDs and four lack patient IDs. Its older ISIC IDs alone do not prove overlap: we found **zero known identifier matches** against the local inventory. It remains a lower-priority, single-class source pending pixel/group review.

**Overlap scope and limits**

The local union includes HAM 10,015, BCN 12,413, DERM12345 12,345, SIIM 33,126, HIBA 1,616 and PH2 200 source/image records, including discarded duplicates and protected-cohort identities. DERM's derived lesion IDs are image proxies; genuine patient IDs are available. HAM/BCN patient IDs are missing. BCN's physically present data match only its official 12,413-image training release; its official test release is absent and must not be confused with our internal protected test partition.

There are 69,369 cached or newly computed SHA256 records; 2,706 images were freshly hashed for this inventory. The remaining hashes were reused from hash-bound manifests, not freshly recomputed from every image. The 346 un-hashed HIBA entries are clinical photographs. No candidate image hashes exist yet, so zero identifier matches must never be reported as zero byte duplicates. The available local dHash coverage is 66,663 records and does not establish full perceptual-duplicate coverage either.

No known cross-collection ISIC/IL/IP matches were found among the five new metadata collections. Cross-dataset patient independence remains unproven even when all available IDs differ. In particular, MILK has no patient identifiers and BCN lacks a global ISIC crosswalk in local filenames.

PH2 is already local and previously inspected; it is not new data or fresh confirmation. HAM/BCN/DERM/SIIM re-packagings should not be counted as new diversity. [ISIC2024 SLICE-3D](https://challenge.isic-archive.com/data/), [PAD-UFES20](https://data.mendeley.com/datasets/zr7vgbcyr2/1), and [DDI](https://ddi-dataset.github.io/index.html) contain clinical or total-body-photography crops rather than the required dermoscopy modality. Their malignancy labels also cannot automatically replace melanoma-specific targets.

**Next bounded use of these findings**

Complete the MILK byte/perceptual overlap and image-quality audit, excluding whole linked lesion pairs and any identified patient connections to all fitting, selection, calibration, scored and protected groups. Unresolved near duplicates remain quarantined. Request missing grouping/crosswalk information through an authorized access process; do not infer patient independence from absent IDs. If eligible cases remain, add a fixed mixed-diagnosis subset to fitting only, maintaining melanoma exposure and controlling negative diagnosis/source mass. Compare against the same clean control using matched seeds, compute and the existing frozen selection/calibration/scoring rules. No data mix or source-specific threshold should be chosen from final scored outcomes.

The target remains at least 95% scored melanoma sensitivity, better specificity, source-level safety limits and the original material-improvement gates. Additional data cannot guarantee this outcome. Any claim of confirmation still requires a genuinely eligible reserved cohort and a frozen operating policy. This task has prepared the screening evidence; it has not established a newly improved model.

Eight label-mapping regression tests pass, including melanoma subtypes, BCC/SCC versus melanoma, indeterminate melanocytic lesions, and benign/malignant collisions. Parsed metadata consistency and join-completeness assertions passed. Independent review verified the metadata hashes and screening semantics.

Saved evidence: case-priority ledger (`artifacts/additional_data_20261107/candidate_priority_ledger.csv`), MILK case list (`artifacts/additional_data_20261107/milk10k_priority_cases.csv`), PROVe reserve screen (`artifacts/additional_data_20261107/prove_ai_reserve_screen.csv`), label audit (`artifacts/additional_data_20261107/label_audit.json`), identity overlap audit (`artifacts/additional_data_20261107/local_inventory/candidate_overlap_summary.json`), metadata hashes and URLs (`artifacts/additional_data_20261107/metadata_provenance.json`). Every candidate remains explicitly **not training-ready**.
