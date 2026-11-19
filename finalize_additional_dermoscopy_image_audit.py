"""Apply the completed MILK image identity screen to a separate candidate ledger.

This reads metadata/hash reports only. It never decodes images, fits a model,
changes labels, or certifies patient independence or training readiness.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / 'artifacts' / 'additional_data_20261107'
PRIORITY_ACTION = 'priority_image_overlap_and_quality_audit_before_any_fitting'
OUTPUTS = ('candidate_priority_ledger_image_screened.csv',
           'milk10k_priority_cases_image_screened.csv',
           'image_screened_prioritization_summary.json')
NEW_FIELDS = ('metadata_screen_next_action', 'image_screening_result',
              'image_screened_excluded', 'image_screened_exclusion_reasons',
              'image_screened_priority', 'image_screened_width',
              'image_screened_height', 'image_screened_raw_width',
              'image_screened_raw_height', 'image_screened_bytes',
              'image_screened_sha256', 'image_screened_dhash')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def truth(value):
    require(str(value).lower() in {'true', 'false', '0', '1'}, 'Invalid boolean value')
    return str(value).lower() in {'true', '1'}


def bound_path(base, name):
    path = (base / name.replace('\\', '/')).resolve()
    require(path.is_relative_to(base.resolve()), 'Binding escapes its report directory')
    return path


def verify_binding(path, expected, bindings):
    path = Path(path).resolve()
    require(sha(path) == expected, 'Hash mismatch: ' + str(path))
    require(path not in bindings or bindings[path] == expected, 'Conflicting input bindings')
    bindings[path] = expected


def verify_inputs(root):
    """Verify both completed reports and every file they explicitly hash-bind."""
    bindings = {}
    old_path = root / 'prioritization_summary.json'
    image_path = root / 'image_overlap' / 'image_overlap_summary.json'
    old, image = read_json(old_path), read_json(image_path)
    verify_binding(old_path, sha(old_path), bindings)
    verify_binding(image_path, sha(image_path), bindings)
    require(old['status'] == 'metadata_audit_complete_image_audit_awaiting_explicit_approval',
            'Unexpected prior screening status')
    require(image['status'] == 'complete' and bool(image.get('completed_at_utc')),
            'Image audit is not complete')
    require(image['policy']['hamming_threshold'] == 3 and
            image['policy']['only_modality'] == 'dermoscopic', 'Unexpected image screening policy')
    require(image['decoded_dermoscopy_images'] == 5240 and
            image['clinical_images_decoded'] == 0, 'Unexpected image audit scope')
    require('candidate_priority_ledger.csv' in old['output_sha256'], 'Candidate ledger is not bound')
    needed = {'image_audit.csv', 'whole_lesion_exclusion_ledger.csv',
              'candidate_internal_duplicate_groups.json', 'download_provenance.json'}
    require(needed <= set(image['outputs_sha256']), 'Required image audit outputs are unbound')
    for section in ('input_sha256', 'output_sha256'):
        for name, digest in old[section].items():
            verify_binding(bound_path(root, name), digest, bindings)
    for entry in image['inputs'].values():
        verify_binding(Path(entry['path']), entry['sha256'], bindings)
    for name, digest in image['outputs_sha256'].items():
        verify_binding(bound_path(root / 'image_overlap', name), digest, bindings)
    require(read_json(root / 'image_overlap' / 'download_provenance.json') == image['download'],
            'Download provenance differs from completed audit')
    # The ZIP is not consumed here; its completed acquisition/audit record is bound.
    return old, image, bindings


def unique_index(rows, field):
    result = {row[field]: row for row in rows}
    require(len(result) == len(rows) and '' not in result, 'Missing/duplicate ' + field)
    return result


def validate_image_evidence(milk, audits, exclusions, internal):
    """Reconstruct the local and internal quarantine sets from hash evidence."""
    by_id, evidence = unique_index(milk, 'isic_id'), unique_index(audits, 'isic_id')
    unique_index(milk, 'lesion_id')
    require(set(by_id) == set(evidence), 'Image audit does not cover exactly the MILK candidates')
    reasons = defaultdict(set)
    expected_groups = {}
    for field, key, reason in [('sha256', 'raw_sha256_groups', 'internal_raw_sha256'),
                               ('dhash', 'equal_dhash_suspected_groups', 'internal_equal_dhash_suspected')]:
        grouped = defaultdict(list)
        for image_id, row in evidence.items():
            value = row[field]
            require(len(value) == (64 if field == 'sha256' else 16) and
                    all(c in '0123456789abcdef' for c in value), 'Malformed image hash')
            grouped[value].append(image_id)
        expected_groups[key] = {h: sorted(ids) for h, ids in grouped.items() if len(ids) > 1}
        declared = internal[key]
        require(all(len(ids) >= 2 and len(ids) == len(set(ids)) for ids in declared.values()),
                'Malformed internal duplicate group')
        require({h: sorted(ids) for h, ids in declared.items()} == expected_groups[key],
                'Internal duplicate groups do not match image audit')
        for ids in expected_groups[key].values():
            for image_id in ids:
                reasons[by_id[image_id]['lesion_id']].add(reason)
    local_reasons = defaultdict(set)
    for image_id, row in evidence.items():
        lesion = by_id[image_id]['lesion_id']
        require(row['lesion_id'] == lesion, 'Image/lesion identity disagreement')
        for field in ('width', 'height', 'raw_width', 'raw_height', 'bytes'):
            require(int(row[field]) > 0, 'Nonpositive image size')
        for field, reason in [('exact_local_matches', 'raw_sha256'),
                               ('near_local_matches', 'suspected_dhash_le3')]:
            require(int(row[field]) >= 0, 'Negative local match count')
            if int(row[field]):
                local_reasons[lesion].add(reason)
                reasons[lesion].add('local_' + reason)
    unique_index(exclusions, 'isic_id')
    by_lesion = defaultdict(list)
    for row in exclusions:
        by_lesion[row['lesion_id']].append(row)
    require(set(by_lesion) == {r['lesion_id'] for r in milk}, 'Exclusion lesion scope differs')
    for lesion, rows in by_lesion.items():
        require(len(rows) == 2 and sum(r['image_type'] == 'dermoscopic' for r in rows) == 1,
                'Whole-lesion ledger must contain the clinical/dermoscopic pair')
        for row in rows:
            require(truth(row['excluded_by_image_overlap_screen']) == bool(local_reasons[lesion]),
                    'Whole-lesion exclusion flag disagrees with image evidence')
            require(set(filter(None, row['overlap_evidence'].split('|'))) == local_reasons[lesion],
                    'Whole-lesion exclusion reasons disagree with image evidence')
            if row['image_type'] == 'dermoscopic':
                require(row['isic_id'] in by_id and by_id[row['isic_id']]['lesion_id'] == lesion,
                        'Whole-lesion dermoscopy identity mismatch')
    return reasons, evidence, expected_groups


def screen_rows(candidates, audits, exclusions, internal):
    require(len({(r['dataset'], r['isic_id']) for r in candidates}) == len(candidates),
            'Candidate dataset/image keys are not unique')
    require(all(r['image_type'] == 'dermoscopic' for r in candidates), 'Non-dermoscopic candidate')
    require(all(not truth(r['training_ready']) and not truth(r['fresh_independence_certified'])
                for r in candidates), 'Prior screening falsely certifies readiness/independence')
    milk = [r for r in candidates if r['dataset'] == 'milk10k']
    reasons, evidence, groups = validate_image_evidence(milk, audits, exclusions, internal)
    screened = []
    for original in candidates:
        row = dict(original)
        require(not (set(NEW_FIELDS) & set(row)), 'Input was already image screened')
        row.update({field: '' for field in NEW_FIELDS})
        row['metadata_screen_next_action'] = original['next_action']
        row['image_screening_result'] = 'not_run_for_this_dataset'
        if row['dataset'] == 'milk10k':
            why = set(reasons.get(row['lesion_id'], set()))
            if truth(row['known_local_overlap']):
                why.add('known_metadata_local_identity')
            excluded = bool(why)
            priority = not excluded and original['next_action'] == PRIORITY_ACTION
            row.update(image_screening_result='whole_lesion_quarantined' if excluded else 'no_flag_in_bounded_image_screen',
                       image_screened_excluded=str(excluded),
                       image_screened_exclusion_reasons='|'.join(sorted(why)),
                       image_screened_priority=str(priority),
                       image_overlap_audit_status='complete_bounded_identity_screen_only',
                       byte_overlap_status='audited_sha256_and_dhash_le3_with_incomplete_local_coverage',
                       resolution_status='measured_from_decoded_dermoscopy_exif_transposed')
            for field in ('width', 'height', 'raw_width', 'raw_height', 'bytes', 'sha256', 'dhash'):
                row['image_screened_' + field] = evidence[row['isic_id']][field]
            if excluded:
                row['next_action'] = 'quarantine_whole_lesion_image_or_known_identity_overlap'
            elif priority:
                row['next_action'] = 'priority_scope_quality_and_source_exposure_review_before_any_fitting'
            elif original['next_action'] == 'review_label_verification_then_image_and_patient_overlap':
                row['next_action'] = 'review_label_verification_quality_and_patient_overlap_before_any_fitting'
        # Binary/auxiliary labels, masks, patient-independence wording and all
        # non-MILK dispositions are copied verbatim from the metadata ledger.
        screened.append(row)
    return screened, groups


def counts(rows, field):
    return dict(sorted(Counter(r[field] for r in rows).items()))


def resolution_summary(rows):
    def describe(values):
        return {'minimum': min(values), 'median': statistics.median(values), 'maximum': max(values)} if values else None
    return {'images': len(rows),
            'width': describe([int(r['image_screened_width']) for r in rows]),
            'height': describe([int(r['image_screened_height']) for r in rows]),
            'short_edge': describe([min(int(r['image_screened_width']), int(r['image_screened_height'])) for r in rows]),
            'aspect_ratio_long_to_short': describe([max(int(r['image_screened_width']), int(r['image_screened_height'])) /
                                                   min(int(r['image_screened_width']), int(r['image_screened_height'])) for r in rows]),
            'width_by_height_counts': dict(sorted(Counter(r['image_screened_width'] + 'x' + r['image_screened_height'] for r in rows).items())),
            'orientation_changed_images': sum((r['image_screened_width'], r['image_screened_height']) !=
                                              (r['image_screened_raw_width'], r['image_screened_raw_height']) for r in rows)}


def describe_subset(rows):
    return {'images': len(rows), 'recorded_lesions': len({r['lesion_id'] for r in rows}),
            'source_class_counts': counts(rows, 'source_class'),
            'binary_label_counts': counts(rows, 'proposed_binary_target'),
            'auxiliary_diagnosis_counts': counts(rows, 'proposed_auxiliary_diagnosis'),
            'auxiliary_mask_counts': counts(rows, 'proposed_auxiliary_mask'),
            'melanoma_subtype_counts': counts([r for r in rows if r['source_class'] == 'MEL'], 'diagnosis_3'),
            'resolution': resolution_summary(rows)}


def main(root=ROOT):
    root = Path(root)
    require(not any((root / name).exists() for name in OUTPUTS), 'New outputs already exist; refusing overwrite')
    old, image, bindings = verify_inputs(root)
    candidates = read_csv(root / 'candidate_priority_ledger.csv')
    audits = read_csv(root / 'image_overlap' / 'image_audit.csv')
    exclusions = read_csv(root / 'image_overlap' / 'whole_lesion_exclusion_ledger.csv')
    internal = read_json(root / 'image_overlap' / 'candidate_internal_duplicate_groups.json')
    screened, groups = screen_rows(candidates, audits, exclusions, internal)
    milk = [r for r in screened if r['dataset'] == 'milk10k']
    before = [r for r in milk if r['metadata_screen_next_action'] == PRIORITY_ACTION]
    after = [r for r in milk if truth(r['image_screened_priority'])]
    excluded = [r for r in milk if truth(r['image_screened_excluded'])]
    local_excluded = [r for r in audits if int(r['exact_local_matches']) or int(r['near_local_matches'])]
    require(len(milk) == 5240 and len(before) == 5007 == old['datasets']['milk10k']['histopathology_labeled_priority_before_pixel_audit'],
            'Expected frozen 5,240/5,007 denominators changed')
    require(len(local_excluded) == image['excluded_candidate_lesions'], 'Completed local exclusion count mismatch')
    for field, kind in [('exact_local_matches', 'raw_sha256'), ('near_local_matches', 'suspected_dhash_le3')]:
        require(sum(int(r[field]) > 0 for r in audits) == image['matches'][kind]['candidate_images'], 'Completed match count mismatch')
    prove = [r for r in screened if r['dataset'] == 'prove_ai']
    require(len(prove) == 603 and sum(truth(r['known_local_overlap']) for r in prove) == 29 ==
            old['datasets']['prove_ai']['known_overlap_excluded_images'], 'PROVe eligibility screen changed')
    # Check every inherited column for other datasets, including their 29 exclusions.
    for original, row in zip(candidates, screened):
        if original['dataset'] != 'milk10k':
            require(all(row[k] == v for k, v in original.items()), 'Non-MILK screening was changed')
    for path, digest in bindings.items():
        require(sha(path) == digest, 'Input changed during finalization: ' + str(path))
    reasons = Counter(reason for r in excluded for reason in r['image_screened_exclusion_reasons'].split('|'))
    result = {'status': 'complete', 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'Metadata and completed hash-report intersection only; no new image decoding or model evaluation',
              'milk10k': {
                  'raw_dermoscopy': describe_subset(milk),
                  'metadata_histopathology_binary_priority_before_image_screen': describe_subset(before),
                  'all_image_screen_excluded': describe_subset(excluded),
                  'image_screen_excluded_from_metadata_priority': describe_subset([r for r in before if truth(r['image_screened_excluded'])]),
                  'final_priority_intersection': describe_subset(after),
                  'not_flagged_by_image_screen_before_label_filter': describe_subset([r for r in milk if not truth(r['image_screened_excluded'])]),
                  'local_overlap_flagged_lesions': len(local_excluded),
                  'exclusion_reason_lesion_counts_non_additive': dict(sorted(reasons.items())),
                  'internal_group_counts': {key: len(value) for key, value in groups.items()},
                  'internal_group_image_counts_non_additive': {key: len({i for ids in value.values() for i in ids}) for key, value in groups.items()},
                  'whole_lesion_exclusions_also_apply_to_paired_clinical_images': True},
              'other_datasets': {dataset: {'images': len(part), 'image_audit_status': 'not_run',
                                          'next_actions_unchanged': counts(part, 'next_action')}
                                 for dataset in sorted({r['dataset'] for r in screened} - {'milk10k'})
                                 for part in [[r for r in screened if r['dataset'] == dataset]]},
              'prove_ai_known_patient_lesion_image_exclusions_preserved': 29,
              'prove_ai_nonoverlap_reserve_rows_preserved': 574,
              'local_hash_coverage_from_completed_audit': image['local_coverage'],
              'training_ready': False, 'patient_independence_certified': False,
              'training_started': False, 'released_model_changed': False,
              'limitations': [
                  'All dHash matches, including equal dHash groups, are suspicions, not confirmed identical images or lesions.',
                  'All members of internal exact/equal-dHash groups and all local flagged lesions are conservatively quarantined; no representative is selected.',
                  'Missing local hashes, transformations and missing MILK patient IDs prevent a claim of absence of overlap or patient independence.',
                  'Clinical paired images were not decoded, but exclusions apply to their whole lesion.',
                  'Internal candidate comparisons cover raw-SHA equality and equal dHash, not all internal radius-3 pairs.',
                  'Priority means further scope, quality, source/exposure and consent/license review before any separately authorized fitting; no model performance improvement is established.',
                  'Melanoma metastases retain positive binary labels and explicit subtype; they are not primary early melanoma examples.',
                  'Non-MILK image audits remain unperformed. PROVe reserve and known identity exclusions are unchanged.'],
              'input_sha256': {str(path.relative_to(PROJECT)): digest for path, digest in bindings.items()},
              'code_sha256': {name: sha(PROJECT / name) for name in [Path(__file__).name, 'test_finalize_additional_dermoscopy_image_audit.py']}}
    for name, rows in zip(OUTPUTS[:2], (screened, milk)):
        with (root / name).open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction='raise')
            writer.writeheader()
            writer.writerows(rows)
    result['output_sha256'] = {name: sha(root / name) for name in OUTPUTS[:2]}
    with (root / OUTPUTS[2]).open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
    print(json.dumps({'status': result['status'], 'raw_milk': len(milk), 'metadata_priority': len(before),
                      'image_screen_excluded': len(excluded), 'final_priority': len(after),
                      'summary': str(root / OUTPUTS[2])}, indent=2))
    return result


if __name__ == '__main__':
    main()
