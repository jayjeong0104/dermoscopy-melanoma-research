"""Guard the single data factor, fitting boundaries and irreversible eval gates."""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import pandas as pd
import milk_diversity_study as study
from foundation_common import save_json, fingerprint
from test_milk_diversity_sampling import fixture


class MilkStudyTests(unittest.TestCase):
    def test_windows_and_wsl_bindings_are_linux_resolvable_before_freeze(self):
        with TemporaryDirectory(dir=study.ROOT / 'artifacts') as directory:
            path = Path(directory) / 'nested/input.json'
            save_json(path, {'unchanged': True})
            name, expected = study.relative(path), study.file_hash(path)
            windows_relative = name.replace('/', '\\')
            bindings = study.merge_input_bindings({}, {windows_relative: expected})
            study.merge_input_bindings(bindings, {name: expected, str(path): expected})
            self.assertEqual(bindings, {name: expected})
            self.assertTrue(all('\\' not in key and not PurePosixPath(key).is_absolute() for key in bindings))
            plan = {'code_sha256': {}, 'input_sha256': bindings}
            study.check_frozen(plan)
            # Exercise the unchanged legacy join under POSIX path semantics even
            # when this regression test itself runs on Windows.
            posix_root = PurePosixPath('/frozen-project')
            def posix_hash(joined):
                self.assertEqual(joined, posix_root / PurePosixPath(name))
                self.assertNotIn('\\', str(joined))
                return expected
            with patch.object(study.legacy, 'ROOT', posix_root), \
                    patch.object(study.legacy, 'file_hash', side_effect=posix_hash):
                study.check_frozen(plan)

    def test_conflicting_input_path_aliases_cannot_silently_overwrite(self):
        with TemporaryDirectory(dir=study.ROOT / 'artifacts') as directory:
            path = Path(directory) / 'input.json'
            save_json(path, {'unchanged': True})
            name, expected = study.relative(path), study.file_hash(path)
            bindings = study.merge_input_bindings({}, {name.replace('/', '\\'): expected})
            with self.assertRaisesRegex(ValueError, 'Conflicting hashes'):
                study.merge_input_bindings(bindings, {name: 'f' * 64})
            self.assertEqual(bindings, {name: expected})

    def test_pretraining_portability_attempt_is_bound_without_protocol_change(self):
        with TemporaryDirectory(dir=study.ROOT / 'artifacts') as directory:
            output = Path(directory)
            previous = output / 'pretraining_attempts/attempt_1'
            old_plan = previous / 'experiment_plan.json'
            save_json(old_plan, {'fixed': 'original scientific policy'})
            record = {'reason': 'Windows path separators', 'original_plan_sha256': study.file_hash(old_plan),
                      'new_training_runs': 0, 'model_outputs_observed': False, 'scientific_protocol_changed': False}
            save_json(previous / 'amendment.json', record)
            note, bindings = study.pretraining_amendment(output)
            self.assertFalse(note['scientific_protocol_changed'])
            self.assertEqual(len(bindings), 2)
            self.assertIn(study.relative(old_plan), bindings)
            study.check_frozen({'code_sha256': {}, 'input_sha256': bindings})
            for changed in ({'model_outputs_observed': True}, {'scientific_protocol_changed': True},
                            {'new_training_runs': 1}, {'original_plan_sha256': 'f' * 64}):
                save_json(previous / 'amendment.json', {**record, **changed})
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'amendment evidence'):
                    study.pretraining_amendment(output)

    def test_arguments_change_only_data_artifact_locations(self):
        left = study.shared.argument_map(study.training_arguments(Path('run'), 'control', 42))
        right = study.shared.argument_map(study.training_arguments(Path('run'), 'candidate', 42))
        expected = {'--manifest', '--fold-assignments', '--output-root', '--sampling-policy-file'}
        self.assertEqual({key for key in left if left[key] != right[key]}, expected)
        self.assertEqual(left['--diagnosis-loss-weight'], '0.25')
        self.assertEqual(right['--diagnosis-loss-weight'], '0.25')
        self.assertEqual(left['--weights'], 'imagenet')
        self.assertEqual(left['--finalization-mode'], 'none')
        self.assertEqual(left['--head-epochs'], '2')
        self.assertEqual(left['--fine-tune-epochs'], '4')

    def test_data_append_preserves_original_rows_and_roles(self):
        base, all_rows = fixture()
        base['split'] = 'train'
        milk = all_rows.loc[all_rows.source.eq('MILK10k')].copy()
        milk['split'] = 'train'
        augmented = pd.concat([base, milk], ignore_index=True)
        folds = base[['split_group_id']].assign(fold=2)
        added = pd.concat([folds, milk[['split_group_id']].assign(fold=2)], ignore_index=True)
        study.validate_augmentation(base, milk, augmented, folds, added)
        for kind in ['role', 'group', 'bytes', 'original', 'fold']:
            m, a, f = milk.copy(), augmented.copy(), added.copy()
            if kind == 'role':
                m.loc[m.index[0], 'study_role'] = 'selection'
            elif kind == 'group':
                m.loc[m.index[0], 'split_group_id'] = base.iloc[0].split_group_id
            elif kind == 'bytes':
                m.loc[m.index[0], 'sha256'] = base.iloc[0].sha256
            elif kind == 'original':
                a.loc[0, 'diagnosis'] = 'MEL'
            else:
                f.loc[len(base), 'fold'] = 0
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                study.validate_augmentation(base, m, a, folds, f)

    def test_incomplete_quality_cannot_be_used(self):
        for evidence in [{'status': 'awaiting_visual_review'},
                         {'status': 'complete', 'protected_outcomes_used': True, 'patient_independence_certified': False},
                         {'status': 'complete', 'protected_outcomes_used': False, 'patient_independence_certified': True}]:
            with patch.object(study, 'read_json', return_value=evidence):
                with self.assertRaisesRegex(ValueError, 'quality review required'):
                    study.quality_evidence(Path('unused'))

    def test_insufficient_disk_stops_without_launch_or_deletion(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            plan = {'minimum_free_bytes_before_each_new_run': 1000000000,
                    'arguments': {'42': {'candidate': []}}}
            with patch.object(study.shutil, 'disk_usage', return_value=SimpleNamespace(free=1)), \
                    patch.object(study, 'child_run') as child:
                with self.assertRaisesRegex(ValueError, 'no checkpoints deleted'):
                    study.train_arm(output, plan, 42, 'candidate')
            child.assert_not_called()
            self.assertEqual(list(output.iterdir()), [])

    def test_bcn_improvement_never_overrides_original_gate_failure(self):
        report = {'pilot_success': False, 'scoring': {
            'control': {'by_source': {'BCN20000': {'specificity': .5}}},
            'candidate': {'by_source': {'BCN20000': {'specificity': .7}}}}}
        self.assertFalse(study.add_bcn_gate(report)['pilot_success'])
        report['pilot_success'] = True
        report['scoring']['candidate']['by_source']['BCN20000']['specificity'] = .5
        self.assertFalse(study.add_bcn_gate(report)['pilot_success'])

    def test_completed_pair_from_another_plan_cannot_resume(self):
        with TemporaryDirectory(dir=study.ROOT / 'artifacts') as directory:
            output = Path(directory)
            pair = output / 'seed_137'
            save_json(pair / 'report.json', {'seed': 137, 'plan_fingerprint': fingerprint({'other': True})})
            save_json(pair / 'pair_complete.json', {'outputs_sha256': {'report.json': study.file_hash(pair / 'report.json')}})
            with patch.object(study, 'check_frozen'), patch.object(study, 'train_arm') as train:
                with self.assertRaisesRegex(ValueError, 'different seed or frozen plan'):
                    study.run_pair(output, {'current': True}, 137)
            train.assert_not_called()

    def test_inner_rejection_never_runs_outer_inference(self):
        with TemporaryDirectory(dir=study.ROOT / 'artifacts') as directory:
            output = Path(directory)
            pair = output / 'seed_137'
            runs = {}
            for arm in ('control', 'candidate'):
                run = pair / arm / 'training/run_fixture'
                runs[arm] = run
                save_json(run / 'model_initialization.json', {'weights': 'same'})
                save_json(run / 'metadata_schema.json', {'age_median': 55})
                save_json(pair / arm / 'selection.json', {'selected': 'fixture'})
                save_json(pair / arm / 'training_complete.json', {'fixture': True})
            def gate(directory, record):
                value = {'passed': False, 'control_score': .65, 'candidate_score': .64}
                save_json(directory / 'inner_selection_gate.json', value)
                return value
            with patch.object(study, 'check_frozen'), \
                    patch.object(study, 'train_arm', side_effect=lambda o,p,s,a:runs[a]), \
                    patch.object(study.shared, 'inner_selection_gate', side_effect=gate), \
                    patch.object(study, 'child_run') as child, patch.object(study, 'verify_inference') as inference:
                report = study.run_pair(output, {'frozen': True}, 137)
            self.assertFalse(report['pilot_success'])
            self.assertTrue(report['outer_evaluation_skipped'])
            child.assert_not_called()
            inference.assert_not_called()
            self.assertFalse(any(pair.glob('*/calibration')))
            self.assertFalse(any(pair.glob('*/scoring')))

    def test_inference_requires_original_loss_and_bound_configuration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run, out = root / 'run', root / 'out'
            save_json(run / 'run_config.json', {'diagnosis_loss_weight': .5})
            save_json(out / 'inference_plan.json', {'run_config_sha256': study.file_hash(run / 'run_config.json')})
            with patch.object(study.legacy, 'verify_inference', return_value={}):
                with self.assertRaisesRegex(ValueError, 'wrong supervised auxiliary loss'):
                    study.verify_inference(out, run, root / 'manifest', {}, 'candidate',
                                           {'diagnosis_loss_weights': {'control': .25, 'candidate': .25}})

    def test_completed_study_resume_does_not_misresolve_quality_marker(self):
        with TemporaryDirectory(dir=study.ROOT / 'artifacts') as directory:
            output = Path(directory)
            quality = output / 'quality/quality_complete.json'
            leaf = output / 'quality/manifest.csv'
            leaf.parent.mkdir(parents=True)
            leaf.write_text('bound quality data', encoding='utf-8')
            save_json(quality, {'status': 'complete', 'outputs_sha256': {
                study.relative(leaf): study.file_hash(leaf)}})
            plan = {'input_sha256': {study.relative(quality): study.file_hash(quality)}}
            save_json(output / 'experiment_plan.json', plan)
            for name in ('study_result.json', 'preflight_reference.json', 'preparation_verification.json',
                         'prepared_sampling_proofs.json', 'seed_42/control/external_control.json'):
                save_json(output / name, {})
            for name in ('data/data_complete.json', 'seed_42/pair_complete.json'):
                leaf_record = (output / name).parent / 'fixture.json'
                save_json(leaf_record, {'fixture': True})
                save_json(output / name, {'outputs_sha256': {'fixture.json': study.file_hash(leaf_record)}})
            with patch.object(study, 'CODE', ()):
                study.write_study_completion(output, plan, {42: {}})
                marker = study.verify_marker(output, 'study_complete.json')
                self.assertEqual(marker['quality_input_sha256'], plan['input_sha256'])
                self.assertNotIn('quality/quality_complete.json', marker['outputs_sha256'])
                save_json(quality, {'changed': True})
                with self.assertRaisesRegex(ValueError, 'quality completion changed'):
                    study.write_study_completion(output, plan, {42: {}})


if __name__ == '__main__':
    unittest.main()
