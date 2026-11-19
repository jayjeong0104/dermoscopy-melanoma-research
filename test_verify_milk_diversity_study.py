"""Independent replay, adversarial policy mutation and unchanged recipe guards."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import controlled_sampling as original
import milk_diversity_sampling as producer
from verify_milk_diversity_study import (MilkVerifier, matching_configs,
    reconstruct_substitution, object_sha, fit_metadata, diagnostic_recipe, portable_binding_keys)


def fixture():
    rows = []
    for source in ('A', 'B', 'MILK10k'):
        diagnoses = ['NV', 'NV', 'BCC', 'BCC', 'MEL', 'MEL']
        if source != 'MILK10k':
            diagnoses += ['UNKNOWN']
        for i, diagnosis in enumerate(diagnoses):
            key = source + str(i)
            rows.append(dict(source=source, image_id=key, sha256=f'{len(rows):064x}',
                image_path='/fixture/' + key, lesion_id=key, split_group_id=key,
                patient_id=None, target=int(diagnosis == 'MEL'), diagnosis=diagnosis,
                diagnosis_label_available=int(diagnosis != 'UNKNOWN'), width=600, height=450,
                study_role='fit', original_fold=2))
    augmented = pd.DataFrame(rows)
    return augmented.loc[augmented.source.ne('MILK10k')].copy(), augmented


def policies(base, augmented, seed=42):
    weights = original.derive_base_source_weights(base)
    kwargs = dict(seed=seed, head_epochs=2, fine_tune_epochs=4,
        steps_per_epoch=1000, batch_size=4, metadata_age_median=55.)
    return original.make_policy(base, weights, **kwargs), producer.make_policy(augmented, weights, **kwargs)


class IndependentMILKTests(unittest.TestCase):
    def test_frozen_plan_rejects_windows_keys_before_any_hash_read(self):
        self.assertTrue(portable_binding_keys({'artifacts/study/data.csv': 'hash', 'driver.py': 'hash'}))
        for key in ('artifacts\\study\\data.csv', 'C:/outside/data.csv', '/mnt/c/data.csv', '../data.csv', './data.csv', 'a//b.csv', '.'):
            with self.subTest(key=key):
                self.assertFalse(portable_binding_keys({key: 'hash'}))
                with TemporaryDirectory() as name:
                    output = Path(name)
                    (output / 'experiment_plan.json').write_text(json.dumps({'input_sha256': {key: 'hash'}, 'code_sha256': {}}), encoding='utf-8')
                    verifier = MilkVerifier(output)
                    with self.assertRaisesRegex(ValueError, 'canonical project-relative POSIX'):
                        verifier.frozen_plan(output, 'experiment_plan.json')
                    self.assertFalse(verifier.hashes)

    def test_independent_replay_all_seeds_unknown_positions_and_probability(self):
        base, augmented = fixture()
        for seed in (42, 137, 314):
            control, candidate = policies(base, augmented, seed)
            expected = np.zeros(len(augmented))
            for stage, spec in control['stages'].items():
                draws, quotas, counts = reconstruct_substitution(base, augmented, spec['draw_indices'], spec['seed'])
                self.assertEqual(draws.tolist(), candidate['stages'][stage]['draw_indices'])
                self.assertEqual(quotas, candidate['stages'][stage]['replacement_quotas'])
                expected += counts
                a = fit_metadata(base).iloc[spec['draw_indices']].reset_index(drop=True)
                b = fit_metadata(augmented).iloc[draws].reset_index(drop=True)
                self.assertTrue(np.array_equal(a[['target', 'diagnosis']], b[['target', 'diagnosis']]))
                self.assertTrue(np.array_equal(a.loc[a.diagnosis.eq('UNKNOWN'), 'image_id'], b.loc[a.diagnosis.eq('UNKNOWN'), 'image_id']))
            np.testing.assert_allclose(expected / 24000, [x['expected_probability'] for x in candidate['images']], atol=1e-15, rtol=0)

    def test_rehashed_position_mutation_is_detected_by_independent_verifier(self):
        base, augmented = fixture()
        control, candidate = policies(base, augmented)
        with TemporaryDirectory() as name:
            output = Path(name); (output / 'policies').mkdir()
            def write():
                for arm, policy in [('control', control), ('candidate', candidate)]:
                    (output / f'policies/{arm}_42.json').write_text(json.dumps(policy), encoding='utf-8')
            write()
            verifier = MilkVerifier(output)
            verifier.verify_policies(42, base, augmented)
            self.assertEqual(verifier.issues, [])
            candidate['stages']['head']['draw_indices'][0] = (candidate['stages']['head']['draw_indices'][0] + 1) % len(augmented)
            candidate['content_sha256'] = object_sha({k: v for k, v in candidate.items() if k != 'content_sha256'})
            write()
            verifier = MilkVerifier(output)
            verifier.verify_policies(42, base, augmented)
            self.assertTrue(any('Independent exact draw schedule' in x for x in verifier.issues))

    def test_config_only_paths_allowed_not_loss_budget_or_preprocessing(self):
        base = dict(manifest='base.csv', fold_assignments='folds.csv', output_root='old', sampling_policy_file='v1.json',
            sampling_policy_file_sha256='old', diagnosis_loss_weight=.25, image_size=300, head_epochs=2, weights='imagenet')
        candidate = {**base, 'manifest': 'augmented.csv', 'fold_assignments': 'augmented_folds.csv',
            'output_root': 'new', 'sampling_policy_file': 'v3.json', 'sampling_policy_file_sha256': 'new'}
        self.assertTrue(matching_configs(base, candidate))
        for key, value in [('diagnosis_loss_weight', .5), ('image_size', 320), ('head_epochs', 3), ('weights', 'project')]:
            self.assertFalse(matching_configs(base, {**candidate, key: value}))

    def test_nonfitting_and_invented_patient_rejected(self):
        base, augmented = fixture(); control, _ = policies(base, augmented)
        for key, value in [('study_role', 'scored'), ('patient_id', 'invented'), ('diagnosis_label_available', 0)]:
            changed = augmented.copy(); changed.loc[changed.source.eq('MILK10k'), key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconstruct_substitution(base, changed, control['stages']['head']['draw_indices'], 42)

    def test_absent_diagnosis_pool_rejected(self):
        base, augmented = fixture(); control, _ = policies(base, augmented)
        changed = augmented.loc[~(augmented.source.eq('MILK10k') & augmented.diagnosis.eq('BCC'))]
        with self.assertRaisesRegex(ValueError, 'Missing diagnosis pool'):
            reconstruct_substitution(base, changed, control['stages']['head']['draw_indices'], 42)

    def test_postdecision_recipe_rejects_changed_threshold_scope_or_checkpoint(self):
        plan = dict(scope='postdecision_inner_selection_only', model_sha256='selected',
            study_role='model_selection', logged_selection_threshold=.12, threshold_refitted=False,
            decision_feedback=False, calibration_scored_test_hiba_access=False, views=1,
            image_size=300, batch_size=4, direct_aggregation='sigmoid_mean_clipped_logit', clip=1e-6,
            mixed_precision_policy='mixed_float16')
        self.assertTrue(diagnostic_recipe(plan, 'selected', .12))
        for key, value in [('logged_selection_threshold', .1), ('threshold_refitted', True), ('model_sha256', 'other'),
            ('study_role', 'scored'), ('decision_feedback', True), ('calibration_scored_test_hiba_access', True)]:
            self.assertFalse(diagnostic_recipe({**plan, key: value}, 'selected', .12))


if __name__ == '__main__':
    unittest.main()
