"""Bounded scientific protocol tests without TensorFlow or training."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import contrast_correction_study as study


def selection(score, checkpoint='model.keras'):
    selected = {'stage': 'finetune', 'epoch_one_based': 3, 'score': score,
        'checkpoint': checkpoint, 'sha256': 'a' * 64}
    return {'selected': selected, 'candidates': [selected], 'calibration_or_scoring_used': False}


class ContrastProtocolTests(unittest.TestCase):
    def test_candidate_arguments_change_only_output_policy_and_contrast(self):
        output = study.OUTPUT
        control = study.shared.argument_map(study.training_arguments(output, 'control', 42))
        for arm, value in study.CANDIDATES.items():
            args = study.shared.argument_map(study.training_arguments(output, arm, 42))
            self.assertEqual(float(args.pop('--contrast-strength')), value)
            for flag in ('--output-root', '--sampling-policy-file'):
                args.pop(flag)
            expected = {k: v for k, v in control.items() if k not in ('--output-root', '--sampling-policy-file')}
            self.assertEqual(args, expected)
            self.assertIn('contrast_correction_20261108', control['--output-root'])
            self.assertEqual(args['--manifest'], str(output / 'data/base_training_manifest.csv'))

    def test_unknown_strength_seed_and_cached_control_training_rejected(self):
        for arm, seed in [('candidate_015', 42), ('candidate_018', 999)]:
            with self.assertRaises(ValueError):
                study.training_arguments(study.OUTPUT, arm, seed)
        with self.assertRaisesRegex(ValueError, 'Unplanned'):
            study.train_arm(study.OUTPUT, {}, 42, 'control')

    def test_only_fixed_metadata_root_allowed(self):
        with self.assertRaises(ValueError):
            study.validate_output(study.ROOT / 'artifacts/other')

    def test_winner_uses_both_inner_scores_and_prefers_018_ties(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = Path(temp)
            for arm in study.CANDIDATES:
                study.save_json(pair / arm / 'selection.json', selection(.7))
            value = study.select_winner(pair)
            self.assertEqual(value['winner_arm'], 'candidate_018')
            self.assertEqual(len(value['candidates']), 2)
            self.assertFalse(value['calibration_or_scoring_used'])
            self.assertEqual(study.select_winner(pair), value)

    def test_winner_is_immutable_after_inner_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = Path(temp)
            study.save_json(pair / 'candidate_018/selection.json', selection(.7))
            study.save_json(pair / 'candidate_010/selection.json', selection(.71))
            self.assertEqual(study.select_winner(pair)['winner_arm'], 'candidate_010')
            study.save_json(pair / 'candidate_018/selection.json', selection(.8))
            with self.assertRaisesRegex(ValueError, 'Frozen'):
                study.select_winner(pair)

    def test_outer_used_or_nonfinite_selection_cannot_choose_winner(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = Path(temp)
            for arm in study.CANDIDATES:
                study.save_json(pair / arm / 'selection.json', selection(.7))
            bad = selection(.7); bad['calibration_or_scoring_used'] = True
            study.save_json(pair / 'candidate_018/selection.json', bad)
            with self.assertRaisesRegex(ValueError, 'inner-only'):
                study.select_winner(pair)

    def test_loser_or_raw_treatment_outer_inference_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = Path(temp); winner = {'winner_arm': 'candidate_018', 'contrast_strength': .18}
            study.save_json(pair / 'candidate/selected_treatment.json', {'arm': 'candidate_018'})
            study.ensure_no_loser_inference(pair, winner)
            (pair / 'candidate_010/calibration').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'winner-only'):
                study.ensure_no_loser_inference(pair, winner)

    def test_bcn_gate_cannot_override_primary_failure(self):
        value = {'pilot_success': False, 'scoring': {'control': {'by_source': {'BCN20000': {'specificity': .3}}},
            'candidate': {'by_source': {'BCN20000': {'specificity': .5}}}}}
        self.assertFalse(study.add_bcn_gate(value)['pilot_success'])
        value['pilot_success'] = True
        value['scoring']['candidate']['by_source']['BCN20000']['specificity'] = .3
        self.assertFalse(study.add_bcn_gate(value)['pilot_success'])

    def test_repeat_requires_full_pilot_success_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            study.save_json(output / 'seed_42/report.json', {'pilot_success': False})
            with patch.object(study, 'check_frozen'), patch.object(study, 'train_arm') as train:
                with self.assertRaisesRegex(ValueError, 'fully passing'):
                    study.run_pair(output, {}, 137)
                train.assert_not_called()

    def test_repeat_cannot_train_runner_up(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp); plan = {'x': 1}
            study.save_json(output / 'seed_42/report.json', {'pilot_success': True, 'plan_fingerprint': study.fingerprint(plan)})
            with patch.object(study, 'check_frozen'), patch.object(study, 'verify_winner', return_value={'winner_arm': 'candidate_018'}):
                with self.assertRaisesRegex(ValueError, 'fixed winning'):
                    study.train_arm(output, plan, 137, 'candidate_010')

    def test_inner_rejection_retains_both_candidates_and_runs_no_outer(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp); pair = output / 'seed_42'; plan = {'hypothesis': 'test'}
            control = output / 'original_control'
            study.save_json(control / 'model_initialization.json', {'sha256': 'same'})
            study.save_json(control / 'metadata_schema.json', {'age_median': 55})
            record = {'run_dir': str(control)}
            study.save_json(pair / 'control/external_control.json', record)
            def train(_output, _plan, seed, arm):
                run = output / ('run_' + arm)
                study.save_json(run / 'model_initialization.json', {'sha256': 'same'})
                study.save_json(run / 'metadata_schema.json', {'age_median': 55})
                study.save_json(pair / arm / 'selection.json', selection(.6 if arm == 'candidate_018' else .59))
                study.save_json(pair / arm / 'external_training_record.json', {'arm': arm})
                study.save_json(pair / arm / 'training.attempts.json', {'attempts': []})
                study.save_json(pair / arm / 'initialization_expectation.json', {'expected': 'same'})
                (pair / arm / 'training.log').write_text('complete')
                return run
            def gate(_pair, _record):
                value = {'passed': False, 'control_score': .65, 'candidate_score': .6}
                study.save_json(pair / 'inner_selection_gate.json', value)
                return value
            with patch.object(study, 'check_frozen'), patch.object(study.shared, 'external_control', return_value=record), \
                 patch.object(study, 'project_path', side_effect=lambda x, *a: Path(x)), \
                 patch.object(study, 'train_arm', side_effect=train) as train_mock, \
                 patch.object(study.shared, 'inner_selection_gate', side_effect=gate), \
                 patch.object(study, 'verify_pair_training'), patch.object(study, 'child_run') as child:
                result = study.run_pair(output, plan, 42)
            self.assertTrue(result['outer_evaluation_skipped'])
            self.assertFalse(result['pilot_success'])
            self.assertEqual(result['attempted_candidate_arms'], list(study.CANDIDATES))
            self.assertEqual(train_mock.call_count, 2); child.assert_not_called()
            marker = study.read_json(pair / 'pair_complete.json')
            for arm in study.CANDIDATES:
                self.assertIn(arm + '/external_training_record.json', marker['outputs_sha256'])
                self.assertIn(arm + '/training.attempts.json', marker['outputs_sha256'])

    def test_failed_pilot_cannot_finish_with_repeats(self):
        with self.assertRaisesRegex(ValueError, 'cannot authorize'):
            study.finish(study.OUTPUT, {}, {42: {'pilot_success': False}, 137: {}}, 1)

    def test_treatment_requires_config_and_full_initialization_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp); arm = 'candidate_018'
            initial = 'a' * 64
            config = {**study.adapter.FIXED_RECIPE, **study.adapter.treatment_config(.18, initial)}
            study.save_json(run / 'run_config.json', config)
            study.save_json(run / 'model_initialization.json', {'sha256': initial})
            proof = {'recipe': study.adapter.recipe(.18), 'all_variable_bytes_and_rng_preserved': True,
                'only_declared_model_config_fields_changed': True, 'initial_fingerprint_before': initial,
                'initial_fingerprint_after': initial, 'expected_initialization_sha256': initial}
            study.save_json(run / 'contrast_treatment_audit.json', proof)
            plan = {'contrast_recipes': {arm: study.adapter.recipe(.18)}}
            study.verify_treatment(run, arm, plan)
            bad = deepcopy(config); bad['contrast_strength'] = .10
            study.save_json(run / 'run_config.json', bad)
            with self.assertRaisesRegex(ValueError, 'wrong or unbound'):
                study.verify_treatment(run, arm, plan)


if __name__ == '__main__':
    unittest.main()
