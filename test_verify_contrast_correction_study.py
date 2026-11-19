"""Independent arithmetic, selection and provenance guard regression checks."""
from copy import deepcopy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import verify_contrast_correction_study as verify


class ContrastVerificationTests(unittest.TestCase):
    def test_winner_uses_inner_only_and_fixed_tie_preference(self):
        values = {'candidate_010': {'score': .7}, 'candidate_018': {'score': .7}}
        self.assertEqual(verify.choose_winner(values), 'candidate_018')
        values['candidate_010']['score'] = .70001
        self.assertEqual(verify.choose_winner(values), 'candidate_010')
        with self.assertRaises(ValueError): verify.choose_winner({'candidate_010': {'score': .8}})
        values['candidate_018']['score'] = float('nan')
        with self.assertRaises(ValueError): verify.choose_winner(values)

    def test_portable_keys_reject_windows_and_aliases_before_linux_dispatch(self):
        self.assertTrue(verify.portable_keys({'artifacts/a.json': 'hash'}))
        for keys in [{'a\\b.json': ''}, {'D:/study/a': ''}, {'../a': ''}, {'./a': ''}, {'a//b': ''}, {'A': '', 'a': ''}]:
            with self.subTest(keys=keys): self.assertFalse(verify.portable_keys(keys))

    def test_recipe_comparison_allows_only_declared_candidate_fields(self):
        control = {'seed': 42, 'dropout_rate': .35, 'diagnosis_loss_weight': .25, 'output_root': 'old'}
        candidate = {**control, 'output_root': 'new', 'contrast_strength': .18, 'expected_initialization_sha256': 'a' * 64}
        self.assertTrue(verify.matching_configs(control, candidate))
        for key, value in [('dropout_rate', .2), ('diagnosis_loss_weight', .5), ('seed', 137), ('new_model_option', True)]:
            self.assertFalse(verify.matching_configs(control, {**candidate, key: value}))
        self.assertFalse(verify.matching_configs({**control, 'contrast_strength': .18}, candidate))

    def test_declared_contrast_recipe_cannot_hide_other_changes(self):
        value = {'version': 1, 'layer': 'augmentation/random_contrast', 'factor': [.18, .18], 'value_range': [0., 1.],
            'original_factor': [0., .18], 'original_value_range': [0., 255.], 'changed_fields': ['factor', 'value_range'], 'inference_changed': False}
        self.assertTrue(verify.valid_recipe(value, .18))
        for key, new in [('factor', [0., .18]), ('value_range', [0., 255.]), ('inference_changed', True), ('changed_fields', ['factor', 'resize'])]:
            self.assertFalse(verify.valid_recipe({**value, key: new}, .18))

    def test_cli_duplicates_or_extra_positionals_fail(self):
        self.assertEqual(verify.arguments_map(['--image-size', '300', '--require-gpu']), {'--image-size': '300', '--require-gpu': True})
        for args in [['--seed', '42', '--seed', '137'], ['--require-gpu', 'junk', 'extra'], ['300']]:
            with self.assertRaises(ValueError): verify.arguments_map(args)

    def test_raw_probability_rank_and_brier_not_clipped(self):
        frame = pd.DataFrame({'target': [0, 1, 0, 1], 'direct_probability': [0., 1e-9, 1.-1e-9, 1.]})
        result = verify.diagnostic_metrics(frame)
        self.assertEqual(result['ROC_AUC'], .75)
        self.assertAlmostEqual(result['Brier'], ((1.-1e-9) ** 2) / 2)
        self.assertEqual(result['confusion_matrix'], [[1, 1], [1, 1]])
        frame.loc[0, 'direct_probability'] = np.inf
        with self.assertRaises(ValueError): verify.diagnostic_metrics(frame)

    def test_source_class_standardization_does_not_weight_large_sources_more(self):
        rows = []
        for i, source in enumerate(verify.SOURCES):
            for target in (0, 1):
                for _ in range((i + 1) * 3):
                    rows.append({'source': source, 'target': target, 'direct_probability': .1 if target == 0 else .8})
        frame = pd.DataFrame(rows); standardized = verify.standardized_metrics(frame)
        self.assertAlmostEqual(standardized['source_class_balanced_BCE'], (-np.log(.9) - np.log(.8)) / 2)
        self.assertEqual(standardized['macro_sensitivity'], 1.)
        self.assertEqual(standardized['macro_specificity'], 1.)
        self.assertIsNone(verify.standardized_metrics(frame.loc[~(frame.source.eq(verify.SOURCES[0]) & frame.target.eq(1))]))

    def test_canonical_aggregation_uses_float64_logit_then_float32(self):
        frame = pd.DataFrame({'lesion_id': ['a', 'a', 'b'], 'direct_probability': [0., .9, 1.]})
        result = verify.canonical_probabilities(frame)
        expected = np.float32(1 / (1 + np.exp(-np.mean(np.log(np.array([1e-6, .9]) / (1 - np.array([1e-6, .9])))))))
        self.assertEqual(result['a'], expected)
        self.assertNotAlmostEqual(float(result['a']), .45)
        self.assertEqual(result.dtype, np.dtype('float32'))
        with self.assertRaises(ValueError): verify.canonical_probabilities(frame.assign(direct_probability=[0, 2, 1]))

    def test_inner_gate_requires_strict_improvement(self):
        self.assertFalse(verify.selection_gate({'score': .65}, {'score': .65}))
        self.assertFalse(verify.selection_gate({'score': .65}, {'score': float('nan')}))
        self.assertTrue(verify.selection_gate({'score': .65}, {'score': .65001}))

    def test_numeric_cache_identity_and_csv_mismatch_are_detected_without_images(self):
        row = dict(source='S', image_id='I', lesion_id='L', split_group_id='G', target=1,
            diagnosis='MEL', diagnosis_label_available=1, sha256='a' * 64, image_path='unused.jpg')
        manifest = pd.DataFrame([row]); images = manifest.assign(direct_probability=.8)
        values = np.asarray([[.8, *([.125] * 8)]], dtype=np.float32); plan = {'fixed': True}
        key = verify.plan_fingerprint({'plan': plan, 'start': 0, 'identities': manifest[verify.IDENTITY].to_dict('records')})
        with TemporaryDirectory(dir=verify.ROOT / 'artifacts') as temporary:
            directory = Path(temporary)
            np.savez(directory / 'images_000000.npz', features=values, fingerprint=key,
                features_sha256=hashlib.sha256(values.tobytes()).hexdigest())
            verifier = verify.ContrastVerifier()
            verifier.prediction_chunks(directory, plan, manifest, images)
            self.assertEqual(verifier.issues, [])
            verifier.prediction_chunks(directory, {'fixed': False}, manifest, images.assign(direct_probability=.4))
            self.assertTrue(any('identity/bytes' in issue for issue in verifier.issues))
            self.assertTrue(any('Image CSV differs' in issue for issue in verifier.issues))


if __name__ == '__main__': unittest.main()
