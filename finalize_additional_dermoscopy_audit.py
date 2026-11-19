"""Combine label and identity screening without creating a training manifest."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'additional_data_20261107'
NAMES = {'milk10k': 'MILK10k', 'prove_ai': 'PROVe-AI', 'clonal_sk_534': 'Clonal_SK',
         'mel_self_485': 'MEL_SELF', 'bcc_subtypes_487': 'BCC_subtypes'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    label_path = OUT / 'label_screening_ledger.csv'
    overlap_path = OUT / 'local_inventory' / 'candidate_overlap_ledger.csv'
    labels = pd.read_csv(label_path).fillna('')
    overlap = pd.read_csv(overlap_path).fillna('')
    expected = json.loads((OUT / 'local_inventory' / 'candidate_overlap_summary.json').read_text())
    assert sha(OUT / 'local_inventory' / 'canonical_identity_union.csv') == expected['input_sha256']['canonical_identity_union.csv']
    labels['collection'] = labels.dataset.map(NAMES)
    joined = labels.merge(overlap, on=['collection', 'isic_id'], validate='one_to_one', how='left', indicator=True)
    assert joined['_merge'].eq('both').all() and len(joined) == len(labels)
    joined = joined.drop(columns='_merge')
    joined['known_local_overlap'] = joined.local_unique_matched_images.astype(int).gt(0)
    joined['longitudinal_binary_conflict'] = False
    audit = json.loads((OUT / 'label_audit.json').read_text())
    conflict_ids = set(audit['datasets']['mel_self_485']['lesions_with_melanoma_vs_other_timepoint_conflicts'])
    joined.loc[joined.dataset.eq('mel_self_485') & joined.lesion_id.isin(conflict_ids), 'longitudinal_binary_conflict'] = True
    joined['next_action'] = 'defer_source_pending_research_and_identity_review'
    milk = joined.dataset.eq('milk10k')
    joined.loc[milk, 'next_action'] = 'review_label_verification_then_image_and_patient_overlap'
    primary = milk & joined.diagnosis_confirm_type.eq('histopathology') & joined.proposed_binary_target.ne('')
    joined.loc[primary, 'next_action'] = 'priority_image_overlap_and_quality_audit_before_any_fitting'
    joined.loc[joined.dataset.eq('prove_ai'), 'next_action'] = 'reserve_only_verify_eligibility_before_any_model_inspection'
    joined.loc[joined.dataset.eq('clonal_sk_534'), 'next_action'] = 'secondary_bkl_supplement_verify_groups_and_control_source_exposure'
    joined.loc[joined.proposed_binary_target.eq(''), 'next_action'] = 'quarantine_diagnosis_requires_adjudication'
    joined.loc[joined.longitudinal_binary_conflict, 'next_action'] = 'quarantine_longitudinal_diagnosis_conflict'
    joined.loc[joined.known_local_overlap, 'next_action'] = 'exclude_known_local_patient_lesion_or_image_link'
    joined['training_ready'] = False
    joined['fresh_independence_certified'] = False
    joined['image_overlap_audit_status'] = 'not_run_pending_explicit_download_approval'
    joined = joined.sort_values(['dataset', 'priority_tier', 'isic_id'])
    joined.to_csv(OUT / 'candidate_priority_ledger.csv', index=False)
    joined[joined.dataset.eq('milk10k')].to_csv(OUT / 'milk10k_priority_cases.csv', index=False)
    reserved = joined[joined.dataset.eq('prove_ai') & ~joined.known_local_overlap]
    reserved.to_csv(OUT / 'prove_ai_reserve_screen.csv', index=False)
    counts = {}
    for dataset, part in joined.groupby('dataset'):
        counts[dataset] = {
            'dermoscopy_images': len(part),
            'known_overlap_excluded_images': int(part.known_local_overlap.sum()),
            'no_known_identifier_overlap_images': int((~part.known_local_overlap).sum()),
            'next_actions': {str(k): int(v) for k, v in part.next_action.value_counts().items()},
        }
    counts['milk10k']['histopathology_labeled_priority_before_pixel_audit'] = int((joined.dataset.eq('milk10k') & joined.next_action.eq('priority_image_overlap_and_quality_audit_before_any_fitting')).sum())
    counts['prove_ai']['reserved_recorded_patients'] = int(reserved.patient_id.nunique())
    counts['prove_ai']['reserve_proposed_binary_counts'] = {str(k): int(v) for k, v in reserved.proposed_binary_target.value_counts(dropna=False).items()}
    result = dict(status='metadata_audit_complete_image_audit_awaiting_explicit_approval', datasets=counts,
                  input_sha256={str(p.relative_to(OUT)): sha(p) for p in [label_path, overlap_path, OUT / 'label_audit.json']},
                  output_sha256={p.name: sha(p) for p in [OUT / 'candidate_priority_ledger.csv', OUT / 'milk10k_priority_cases.csv', OUT / 'prove_ai_reserve_screen.csv']},
                  training_started=False, released_model_changed=False,
                  guarantees=['No candidate is certified new, patient independent, training ready, or performance improving.',
                              'No thresholds or protected model outcomes were used in these metadata screens.'])
    (OUT / 'prioritization_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
