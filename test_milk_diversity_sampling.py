"""Diagnosis/position preservation, bounded exposure and complete policy replay."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
import controlled_sampling as original
import milk_diversity_sampling as sampler


def fixture():
    rows = []
    for source in ['A', 'B']:
        for i, diagnosis in enumerate(['NV', 'NV', 'NV', 'MEL', 'MEL', 'UNKNOWN']):
            identity = source + str(i)
            rows.append(dict(source=source, image_id=identity, sha256=f'{len(rows):064x}',
                image_path='/fixture/' + identity, lesion_id=identity, split_group_id=identity,
                patient_id=None, target=int(diagnosis == 'MEL'), diagnosis=diagnosis,
                diagnosis_label_available=int(diagnosis != 'UNKNOWN'), width=600, height=450, study_role='fit'))
    base = pd.DataFrame(rows)
    for diagnosis in ['MEL', 'NV']:
        for i in range(3):
            identity = 'M' + diagnosis + str(i)
            rows.append(dict(source='MILK10k', image_id=identity, sha256=f'{len(rows):064x}',
                image_path='/fixture/' + identity, lesion_id=identity, split_group_id=identity,
                patient_id=None, target=int(diagnosis == 'MEL'), diagnosis=diagnosis,
                diagnosis_label_available=1, width=600, height=450, study_role='fit'))
    return base, pd.DataFrame(rows)


def policy(frame, base, seed=42):
    return sampler.make_policy(frame, original.derive_base_source_weights(base), seed=seed,
        head_epochs=2, fine_tune_epochs=4, steps_per_epoch=8, batch_size=4, metadata_age_median=55.)


class MilkSamplingTests(unittest.TestCase):
    def test_exact_binary_budget_and_all_diagnosis_positions_preserved(self):
        base, frame = fixture()
        for seed in [42, 137, 314]:
            candidate = policy(frame, base, seed)
            control = original.make_policy(base, original.derive_base_source_weights(base), seed=seed,
                head_epochs=2, fine_tune_epochs=4, steps_per_epoch=8, batch_size=4, metadata_age_median=55.)
            self.assertEqual(candidate['base_policy_content_sha256'], control['content_sha256'])
            left, right = original.canonical_frame(base), original.canonical_frame(frame)
            for stage in ['head', 'finetune']:
                a = left.iloc[control['stages'][stage]['draw_indices']].reset_index(drop=True)
                b = right.iloc[candidate['stages'][stage]['draw_indices']].reset_index(drop=True)
                replaced = b.source.eq('MILK10k')
                for target in [0, 1]:
                    self.assertEqual(int((replaced & b.target.eq(target)).sum()), int(b.target.eq(target).sum()) // 4)
                for column in ['target', 'diagnosis', 'diagnosis_label_available']:
                    self.assertTrue(a[column].equals(b[column]))
                self.assertTrue(a.loc[~replaced, ['source', 'image_id']].equals(b.loc[~replaced, ['source', 'image_id']]))
                self.assertTrue(b.loc[a.diagnosis.eq('UNKNOWN'), 'source'].ne('MILK10k').all())
                self.assertGreater(candidate['stages'][stage]['unsupported_draws_unchanged'], 0)
                for row in candidate['stages'][stage]['replacement_quotas']:
                    class_count = int(a.target.eq(row['target']).sum())
                    ideal = class_count / 4 * row['control_draws'] / row['supported_class_draws']
                    self.assertLess(abs(row['replacement_draws'] - ideal), 1 + 1e-12)

    def test_replay_and_tamper_rejection_including_rehashed_draw(self):
        base, frame = fixture()
        candidate = policy(frame, base)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.json'
            path.write_text(json.dumps(candidate))
            loaded, aligned = sampler.load_policy(path, frame.sample(frac=1, random_state=7).reset_index(drop=True))
            self.assertEqual(loaded, candidate)
            self.assertEqual(len(aligned['head']), 64)
            changed = deepcopy(candidate)
            changed['stages']['head']['draw_indices'][0] = (changed['stages']['head']['draw_indices'][0] + 1) % len(frame)
            changed['content_sha256'] = original.digest({k: v for k, v in changed.items() if k != 'content_sha256'})
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'persisted draws changed'):
                sampler.load_policy(path, frame)

    def test_v1_route_is_exact_original(self):
        base, _ = fixture()
        control = original.make_policy(base, original.derive_base_source_weights(base), metadata_age_median=55.)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'control.json'
            path.write_text(json.dumps(control))
            a, ad = original.load_policy(path, base)
            b, bd = sampler.load_policy(path, base)
            self.assertEqual(a, b)
            self.assertTrue(all(np.array_equal(ad[k], bd[k]) for k in ad))
            self.assertEqual(original.exposure_report(base, a), sampler.exposure_report(base, b))

    def test_probability_mass_and_unknown_retention_are_explicit(self):
        base, frame = fixture()
        candidate = policy(frame, base)
        values = pd.DataFrame(candidate['images'])
        self.assertAlmostEqual(values.expected_probability.sum(), 1.)
        self.assertAlmostEqual(values.loc[values.source.eq('MILK10k'), 'expected_probability'].sum(), .25)
        report = sampler.exposure_report(frame, candidate)
        self.assertEqual(report['draws'], 192)
        self.assertIn('Conditional', report['milk_substitution']['expected_probability_interpretation'])
        self.assertIn('UNKNOWN', report['milk_substitution']['unsupported_diagnosis_rule'])

    def test_missing_supported_pool_and_nonfitting_data_rejected(self):
        base, frame = fixture()
        for kind in ['pool', 'role', 'patient', 'mask']:
            changed = frame.copy()
            if kind == 'pool':
                changed = changed.loc[~(changed.source.eq('MILK10k') & changed.diagnosis.eq('NV'))]
            elif kind == 'role':
                changed.loc[changed.source.eq('MILK10k'), 'study_role'] = 'selection'
            elif kind == 'patient':
                changed.loc[changed.source.eq('MILK10k'), 'patient_id'] = 'invented'
            else:
                changed.loc[changed.source.eq('MILK10k'), 'diagnosis_label_available'] = 0
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                policy(changed, base)


if __name__ == '__main__':
    unittest.main()
