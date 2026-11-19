"""Build an auditable metadata screening ledger, never a training-ready manifest.

No images or protected predictions are read. No split/threshold/model is changed.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'additional_data_20261107'
META = OUT / 'metadata'
SOURCES = {
    'milk10k': 'milk10k.csv', 'prove_ai': 'prove-ai.csv',
    'clonal_sk_534': 'clonal_sk_534.csv', 'mel_self_485': 'mel_self_485.csv',
    'bcc_subtypes_487': 'bcc_subtypes_487.csv',
}
MEL_BRANCH = 'Malignant melanocytic proliferations (Melanoma)'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return pd.read_csv(META / name, dtype=str).fillna('')


def binary_label(row):
    """Keep melanoma separate from generic malignancy and uncertain collision labels."""
    branch = row.get('diagnosis_2', '')
    if branch == MEL_BRANCH:
        return 1, 'explicit_melanoma'
    if branch == 'Indeterminate melanocytic proliferations':
        return None, 'quarantine_indeterminate_melanocytic'
    if branch == 'Collision - At least one malignant proliferation':
        return None, 'quarantine_malignant_collision_components_unspecified'
    if row.get('diagnosis_1') == 'Benign' or branch in {
        'Malignant adnexal epithelial proliferations - Follicular',
        'Malignant epidermal proliferations', 'Indeterminate epidermal proliferations',
    }:
        return 0, 'explicit_non_melanoma'
    return None, 'quarantine_insufficient_diagnosis'


def auxiliary_label(row, target):
    if target is None:
        return 'UNKNOWN', 0
    if target == 1:
        return 'MEL', 1
    # Preserve the source diagnosis; this proposed mapping is not applied to training.
    # AKIEC merges AK and intraepidermal carcinoma in historical HAM supervision.
    # This does not establish whether every BCN SCC label excludes in-situ disease.
    dx = row.get('diagnosis_3', '')
    mapping = {
        'Nevus': 'NV', 'Basal cell carcinoma': 'BCC',
        'Seborrheic keratosis': 'BKL', 'Lichen planus like keratosis': 'BKL',
        'Solar lentigo': 'BKL', 'Lentigo NOS': 'BKL',
        'Solar or actinic keratosis': 'AK', 'Squamous cell carcinoma in situ': 'AK',
        'Squamous cell carcinoma, Invasive': 'SCC', 'Keratoacanthoma': 'SCC',
        'Dermatofibroma': 'DF', 'Hemangioma': 'VASC', 'Angiokeratoma': 'VASC',
        'Pyogenic granuloma': 'VASC',
    }
    if row.get('diagnosis_2', '').startswith('Collision'):
        return 'UNKNOWN', 0
    label = mapping.get(dx, 'UNKNOWN')
    return label, int(label != 'UNKNOWN')


def count(series):
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def build():
    provenance = json.loads((OUT / 'metadata_provenance.json').read_text(encoding='utf-8'))
    for entry in provenance['files']:
        assert sha(entry['file']) == entry['sha256'], entry['file']
    milk = read('milk10k.csv')
    gt = read('milk10k_training_gt.csv')
    classes = list(gt.columns[1:])
    labels = gt[classes].astype(int)
    assert labels.isin([0, 1]).all().all() and labels.sum(axis=1).eq(1).all()
    assert not gt.lesion_id.duplicated().any()
    gt['source_class'] = labels.idxmax(axis=1)
    assert milk.groupby('lesion_id').size().eq(2).all()
    assert milk.groupby('lesion_id').image_type.nunique().eq(2).all()
    assert set(milk.lesion_id) == set(gt.lesion_id)
    milk = milk.merge(gt[['lesion_id', 'source_class']], on='lesion_id', validate='many_to_one')
    assert milk.source_class.eq('MEL').equals(milk.diagnosis_2.eq(MEL_BRANCH))
    supplement = read('milk10k_training_supp.csv')
    assert set(supplement.isic_id) == set(milk.isic_id)
    milk = milk.merge(supplement[['isic_id', 'diagnosis_full']], on='isic_id', validate='one_to_one')
    inp = read('milk10k_training_input.csv')
    assert set(inp.isic_id) == set(milk.isic_id)
    milk = milk.merge(inp[['isic_id', 'skin_tone_class', 'site']], on='isic_id', validate='one_to_one')
    # The official DOI and challenge snapshots differ in serialization only for these fields.
    version_checks = {}
    for a, b, key in [
        ('milk10k_training_gt.csv', 'milk10k_challenge_gt.csv', 'lesion_id'),
        ('milk10k_training_supp.csv', 'milk10k_challenge_supplement.csv', 'isic_id'),
        ('milk10k_training_input.csv', 'milk10k_challenge_metadata.csv', 'isic_id'),
    ]:
        x, y = read(a).sort_values(key).reset_index(drop=True), read(b).sort_values(key).reset_index(drop=True)
        assert x[key].equals(y[key])
        if key == 'lesion_id':
            equal = x.drop(columns=key).astype(float).equals(y.drop(columns=key).astype(float))
        else:
            # Pandas parses decimal representations consistently for non-diagnostic floats.
            x, y = pd.read_csv(META / a).sort_values(key).reset_index(drop=True), pd.read_csv(META / b).sort_values(key).reset_index(drop=True)
            equal = x.fillna('').astype(str).equals(y.fillna('').astype(str))
        assert equal, (a, b)
        version_checks[a] = dict(compared_to=b, parsed_values_identical=True)

    rows = []
    summary = {}
    for source, name in SOURCES.items():
        frame = milk.copy() if source == 'milk10k' else read(name)
        assert not frame.isic_id.duplicated().any()
        derm = frame[frame.image_type.eq('dermoscopic')].copy()
        dataset = {
            'metadata_rows': len(frame), 'dermoscopy_rows': len(derm),
            'recorded_lesions': int(derm.get('lesion_id', pd.Series(dtype=str)).replace('', pd.NA).nunique()),
            'recorded_patients': int(derm.get('patient_id', pd.Series(dtype=str)).replace('', pd.NA).nunique()),
            'diagnosis_confirm_type': count(derm.diagnosis_confirm_type),
            'licenses': count(derm.copyright_license),
            'diagnosis_3': count(derm.diagnosis_3),
            'patient_id_missing': int(derm.get('patient_id', pd.Series('', index=derm.index)).eq('').sum()),
            'lesion_id_missing': int(derm.get('lesion_id', pd.Series('', index=derm.index)).eq('').sum()),
        }
        for row in derm.to_dict('records'):
            target, reason = binary_label(row)
            aux, mask = auxiliary_label(row, target)
            row.update(dataset=source, proposed_binary_target=target,
                       label_screening=reason, proposed_auxiliary_diagnosis=aux,
                       proposed_auxiliary_mask=mask,
                       training_ready=False,
                       byte_overlap_status='not_assessed_no_candidate_image_bytes',
                       patient_independence='unproven_cross_dataset',
                       resolution_status='not_in_downloaded_metadata',
                       priority_tier='deferred')
            if source == 'milk10k':
                row['proposed_role'] = 'training_acquisition_candidate'
                if target is None:
                    row['priority_tier'] = 'quarantine_label'
                elif row['diagnosis_confirm_type'] != 'histopathology':
                    row['priority_tier'] = 'secondary_verification_required'
                elif aux == 'MEL':
                    row['priority_tier'] = '1_melanoma_sensitivity_anchor'
                elif row['source_class'] in {'NV', 'BKL'}:
                    row['priority_tier'] = '1_nevus_keratosis_lookalikes'
                elif aux in {'BCC', 'AK', 'SCC'}:
                    row['priority_tier'] = '2_other_cancers_and_ak_control_exposure'
                else:
                    row['priority_tier'] = '3_other_non_melanoma'
            elif source == 'prove_ai':
                row['proposed_role'] = 'reserve_confirmation_candidate_eligibility_unproven'
                row['priority_tier'] = 'reserve_no_model_inspection' if target is not None else 'quarantine_label'
            elif source == 'clonal_sk_534':
                row['proposed_role'] = 'targeted_supplement_pending_identity_and_source_controls'
                row['priority_tier'] = 'secondary_bkl_identity_review'
            elif source == 'mel_self_485':
                row['proposed_role'] = 'defer_acquisition_shift_weak_labels_longitudinal_conflicts'
            else:
                row['proposed_role'] = 'defer_archival_reuse_single_class_source'
            rows.append(row)
        if source == 'milk10k':
            dataset['classes'] = count(derm.source_class)
            dataset['class_by_confirmation'] = pd.crosstab(derm.source_class, derm.diagnosis_confirm_type).to_dict()
            dataset['skin_tones'] = count(derm.skin_tone_class)
            dataset['image_manipulation'] = count(derm.image_manipulation)
            dataset['melanoma_subtypes'] = count(derm[derm.source_class.eq('MEL')].diagnosis_3)
            dataset['explicit_legacy_crosswalk_field_available'] = False
            dataset['center_per_row_available'] = False
        if source == 'mel_self_485':
            tmp = derm.assign(mel=derm.diagnosis_2.eq(MEL_BRANCH))
            dataset['melanoma_images'] = int(tmp.mel.sum())
            dataset['melanoma_recorded_lesions'] = int(tmp.loc[tmp.mel, 'lesion_id'].nunique())
            dataset['melanoma_recorded_patients'] = int(tmp.loc[tmp.mel, 'patient_id'].nunique())
            conflict = tmp.groupby('lesion_id').mel.nunique().gt(1)
            dataset['lesions_with_melanoma_vs_other_timepoint_conflicts'] = conflict[conflict].index.tolist()
        summary[source] = dataset

    ledger = pd.DataFrame(rows)
    ledger['proposed_binary_target'] = ledger.proposed_binary_target.astype('Int64')
    ledger.to_csv(OUT / 'label_screening_ledger.csv', index=False)
    for source in summary:
        part = ledger[ledger.dataset.eq(source)]
        summary[source]['proposed_binary_counts'] = count(part.proposed_binary_target)
        summary[source]['label_screening'] = count(part.label_screening)
    result = dict(datasets=summary, milk_snapshot_checks=version_checks,
                  input_hashes={p.name: sha(p) for p in META.glob('*.csv')},
                  restrictions=[
                      'Screening recommendations only: no candidate is training ready.',
                      'No image bytes, perceptual duplicates, resolution or visual label adjudication audited.',
                      'No global patient independence certification; MILK has no patient IDs or per-row center.',
                      'Official description mentions prior ISIC IDs, but downloaded tables expose no separate legacy crosswalk field; aliases remain unverified.',
                      'Protected cohorts were checked for identity only; no protected outcomes or predictions used.',
                      'PROVe-AI labels inspected for taxonomy/eligibility only; no model evaluation. Original endpoint must not be silently redefined.',
                  ])
    (OUT / 'label_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: {f: v for f, v in info.items() if f in ['dermoscopy_rows', 'proposed_binary_counts', 'recorded_lesions', 'recorded_patients', 'label_screening']} for k, info in summary.items()}, indent=2))


if __name__ == '__main__':
    build()
