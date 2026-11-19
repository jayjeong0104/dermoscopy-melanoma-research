"""Synthetic integrity checks; no images, download, training or predictions."""
import copy
from pathlib import Path
import tempfile
import unittest

import finalize_additional_dermoscopy_image_audit as finalizer


def fixture():
    candidates, audits, exclusions = [], [], []
    for i in range(4):
        image_id, lesion = 'I' + str(i), 'L' + str(i)
        candidates.append(dict(dataset='milk10k', isic_id=image_id, lesion_id=lesion,
                               image_type='dermoscopic', next_action=finalizer.PRIORITY_ACTION,
                               known_local_overlap='False', training_ready='False',
                               fresh_independence_certified='False', patient_independence='unproven_cross_dataset',
                               proposed_binary_target='1.0' if i == 3 else '0.0',
                               proposed_auxiliary_diagnosis='MEL' if i == 3 else 'UNKNOWN',
                               proposed_auxiliary_mask='1' if i == 3 else '0'))
        audits.append(dict(isic_id=image_id, lesion_id=lesion, sha256=f'{i:064x}', dhash=f'{i:016x}',
                           width='600', height='450', raw_width='600', raw_height='450', bytes='1000',
                           exact_local_matches='0', near_local_matches='0'))
        for modality, prefix in [('dermoscopic', 'I'), ('clinical: close-up', 'C')]:
            exclusions.append(dict(isic_id=prefix + str(i), lesion_id=lesion, image_type=modality,
                                   excluded_by_image_overlap_screen='0', overlap_evidence=''))
    return candidates, audits, exclusions, {'raw_sha256_groups': {}, 'equal_dhash_suspected_groups': {}}


class PostImageScreenTests(unittest.TestCase):
    def test_local_suspicion_and_internal_equality_union_preserves_labels(self):
        candidates, audits, exclusions, internal = fixture()
        audits[0]['near_local_matches'] = '4'
        for row in exclusions[:2]:
            row.update(excluded_by_image_overlap_screen='1', overlap_evidence='suspected_dhash_le3')
        audits[1]['dhash'] = audits[0]['dhash']
        internal['equal_dhash_suspected_groups'][audits[0]['dhash']] = ['I0', 'I1']
        candidates[2]['next_action'] = 'quarantine_diagnosis_requires_adjudication'
        candidates[2]['proposed_binary_target'] = ''
        original = copy.deepcopy(candidates)
        screened, _ = finalizer.screen_rows(candidates, audits, exclusions, internal)
        self.assertEqual([r['image_screened_excluded'] for r in screened], ['True', 'True', 'False', 'False'])
        self.assertEqual([r['image_screened_priority'] for r in screened], ['False', 'False', 'False', 'True'])
        self.assertIn('suspected', screened[0]['image_screened_exclusion_reasons'])
        self.assertIn('internal_equal_dhash_suspected', screened[1]['image_screened_exclusion_reasons'])
        for before, after in zip(original, screened):
            for key in ('proposed_binary_target', 'proposed_auxiliary_diagnosis', 'proposed_auxiliary_mask',
                        'training_ready', 'fresh_independence_certified', 'patient_independence'):
                self.assertEqual(before[key], after[key])
        self.assertEqual(original, candidates)

    def test_internal_exact_group_quarantines_every_member(self):
        candidates, audits, exclusions, internal = fixture()
        audits[2]['sha256'] = audits[3]['sha256']
        internal['raw_sha256_groups'][audits[3]['sha256']] = ['I2', 'I3']
        screened, _ = finalizer.screen_rows(candidates, audits, exclusions, internal)
        self.assertTrue(all(r['image_screened_excluded'] == 'True' for r in screened[2:]))
        self.assertEqual(screened[3]['proposed_binary_target'], '1.0')

    def test_non_milk_reserve_and_exclusion_unchanged(self):
        candidates, audits, exclusions, internal = fixture()
        for linked in [True, False]:
            row = dict(candidates[0], dataset='prove_ai', isic_id='P' + str(linked),
                       known_local_overlap=str(linked),
                       next_action='exclude_known_local_patient_lesion_or_image_link' if linked else
                                   'reserve_only_verify_eligibility_before_any_model_inspection')
            candidates.append(row)
        screened, _ = finalizer.screen_rows(candidates, audits, exclusions, internal)
        for original, after in zip(candidates[-2:], screened[-2:]):
            self.assertTrue(all(after[k] == v for k, v in original.items()))
            self.assertEqual(after['image_screening_result'], 'not_run_for_this_dataset')
            self.assertEqual(after['image_screened_excluded'], '')

    def test_incomplete_or_mismatched_image_scope_rejected(self):
        for mutation in ('missing', 'duplicate', 'lesion'):
            candidates, audits, exclusions, internal = fixture()
            if mutation == 'missing':
                audits.pop()
            elif mutation == 'duplicate':
                audits.append(dict(audits[0]))
            else:
                audits[0]['lesion_id'] = 'wrong'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                finalizer.screen_rows(candidates, audits, exclusions, internal)

    def test_clinical_pair_cannot_escape_local_quarantine(self):
        candidates, audits, exclusions, internal = fixture()
        audits[0]['exact_local_matches'] = '1'
        exclusions[0].update(excluded_by_image_overlap_screen='1', overlap_evidence='raw_sha256')
        with self.assertRaisesRegex(ValueError, 'Whole-lesion exclusion'):
            finalizer.screen_rows(candidates, audits, exclusions, internal)

    def test_missing_internal_group_cannot_let_duplicate_through(self):
        candidates, audits, exclusions, internal = fixture()
        audits[1]['dhash'] = audits[0]['dhash']
        with self.assertRaisesRegex(ValueError, 'Internal duplicate groups'):
            finalizer.screen_rows(candidates, audits, exclusions, internal)

    def test_changed_hash_binding_and_output_overwrite_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.csv'
            path.write_text('first', encoding='utf-8')
            digest = finalizer.sha(path)
            path.write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Hash mismatch'):
                finalizer.verify_binding(path, digest, {})
            (Path(directory) / finalizer.OUTPUTS[0]).write_text('preserve', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'refusing overwrite'):
                finalizer.main(Path(directory))
            self.assertEqual((Path(directory) / finalizer.OUTPUTS[0]).read_text(), 'preserve')

    def test_invalid_readiness_size_and_boolean_rejected(self):
        for mutation in ('ready', 'size', 'boolean'):
            candidates, audits, exclusions, internal = fixture()
            if mutation == 'ready':
                candidates[0]['training_ready'] = 'True'
            elif mutation == 'size':
                audits[0]['width'] = '0'
            else:
                candidates[0]['known_local_overlap'] = 'maybe'
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                finalizer.screen_rows(candidates, audits, exclusions, internal)

    def test_resolution_is_measured_and_empty_subsets_supported(self):
        candidates, audits, exclusions, internal = fixture()
        screened, _ = finalizer.screen_rows(candidates, audits, exclusions, internal)
        result = finalizer.resolution_summary(screened)
        self.assertEqual(result['short_edge'], {'minimum': 450, 'median': 450.0, 'maximum': 450})
        self.assertEqual(result['width_by_height_counts'], {'600x450': 4})
        self.assertIsNone(finalizer.resolution_summary([])['width'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
