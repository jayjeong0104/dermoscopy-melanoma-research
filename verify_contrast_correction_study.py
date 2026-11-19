"""Independent metadata/prediction verification for the bounded contrast study.

No trainer, sampler, evaluator or TensorFlow imports. D training files use the
fixed scoped resolver; C completion records never contain absolute D outputs.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from contrast_storage import ScopedStorage, canonical_relative, TRAINING_ROOT_WINDOWS
from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, META, PINS,
    IDENTITY, KEYS, read, local, instant, object_sha, recompute_allocation, scheduled_indices)
from verify_bcn_border_study import BCNBorderVerifier, plan_fingerprint
from verify_positive_tail_study_postrun import selection_gate
from verify_controlled_error_study import point_metrics

DEFAULT = ROOT / 'artifacts/contrast_correction_20261108'
CANDIDATES = {'candidate_018': .18, 'candidate_010': .10}
SEEDS = (42, 137, 314)
TREATMENT = {'contrast_strength', 'contrast_correction', 'contrast_adapter_sha256', 'contrast_original_trainer_sha256', 'expected_initialization_sha256'}
PATH_FIELDS = {'manifest', 'fold_assignments', 'output_root', 'sampling_policy_file', 'sampling_policy_file_sha256', 'resume_run_dir'}
CONTROL_SHA = '4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f'
TRAINER_SHA = '709bdf3eee0a49bcc53e817f701de997f5c47d6e98f9df2249e55f0a0c52287d'
AUDIT = ROOT / 'artifacts/fit_regime_20261108'
THRESHOLD = .1932803392410278
SOURCES = ('BCN20000', 'DERM12345', 'HAM10000')


def portable_keys(mapping):
    try:
        for name in mapping: canonical_relative(name)
        return len({name.casefold() for name in mapping}) == len(mapping)
    except (TypeError, ValueError):
        return False


def choose_winner(selections):
    if set(selections) != set(CANDIDATES):
        raise ValueError('Exactly the two fixed pilot candidates are required.')
    if not all(math.isfinite(float(value['score'])) for value in selections.values()):
        raise ValueError('Candidate inner scores must be finite.')
    return max(CANDIDATES, key=lambda arm: (selections[arm]['score'], CANDIDATES[arm]))


def matching_configs(control, candidate):
    return {k: v for k, v in control.items() if k not in PATH_FIELDS} == {
        k: v for k, v in candidate.items() if k not in PATH_FIELDS | TREATMENT}


def valid_recipe(value, strength):
    return (value.get('version') == 1 and value.get('layer') == 'augmentation/random_contrast'
        and value.get('factor') == [strength, strength] and value.get('value_range') == [0., 1.]
        and value.get('original_factor') == [0., .18] and value.get('original_value_range') == [0., 255.]
        and value.get('changed_fields') == ['factor', 'value_range'] and value.get('inference_changed') is False)


def arguments_map(arguments):
    result = {}; i = 0
    while i < len(arguments):
        key = arguments[i]
        if not isinstance(key, str) or not key.startswith('--') or key in result:
            raise ValueError('CLI recipe contains a duplicate or positional argument.')
        if i + 1 < len(arguments) and not arguments[i + 1].startswith('--'):
            result[key] = arguments[i + 1]; i += 2
        else:
            result[key] = True; i += 1
    return result


def diagnostic_metrics(frame):
    if frame.empty: return {'rows': 0}
    y = frame.target.to_numpy(int); p = frame.direct_probability.to_numpy(float)
    point = point_metrics(y, p, THRESHOLD); q = np.clip(p, 1e-6, 1 - 1e-6)
    loss = -(y * np.log(q) + (1 - y) * np.log1p(-q))
    b0 = float(loss[y == 0].mean()) if (y == 0).any() else None
    b1 = float(loss[y == 1].mean()) if (y == 1).any() else None
    return {'rows': len(frame), 'positives': int(y.sum()), 'prevalence': float(y.mean()), 'BCE': float(loss.mean()),
        'Brier': point['brier_score'], 'class_balanced_BCE': (b0 + b1) / 2 if b0 is not None and b1 is not None else None,
        'negative_BCE': b0, 'positive_BCE': b1, 'ROC_AUC': point['roc_auc'], 'average_precision': point['pr_auc'],
        'sensitivity': point['sensitivity'], 'specificity': point['specificity'], 'threshold': THRESHOLD,
        'confusion_matrix': point['confusion_matrix']}


def standardized_metrics(frame):
    rows = []
    for source in SOURCES:
        for target in (0, 1):
            part = frame.loc[frame.source.eq(source) & frame.target.eq(target)]
            if part.empty: return None
            rows.append(diagnostic_metrics(part))
    return {'source_class_balanced_BCE': float(np.mean([r['BCE'] for r in rows])),
        'source_class_balanced_Brier': float(np.mean([r['Brier'] for r in rows])),
        'macro_sensitivity': float(np.mean([r['sensitivity'] for r in rows[1::2]])),
        'macro_specificity': float(np.mean([r['specificity'] for r in rows[::2]]))}


def canonical_probabilities(images):
    p = images.direct_probability.to_numpy(dtype='float64')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any(): raise ValueError('Invalid image probabilities.')
    q = np.clip(p, 1e-6, 1 - 1e-6)
    grouped = images.assign(_logit=np.log(q / (1 - q))).groupby('lesion_id')._logit.mean()
    return pd.Series((1 / (1 + np.exp(-grouped.to_numpy()))).astype('float32'), index=grouped.index)


class ContrastVerifier(BCNBorderVerifier):
    def __init__(self, output=DEFAULT):
        super().__init__(output)
        self.scope = ScopedStorage()

    def digest(self, path):
        path = self.scope.resolve(path, must_exist=True)
        if path.is_relative_to(ROOT / 'artifacts/fit_regime_20261108/augmentation') and path.name.startswith('contact_sheet_'):
            if path not in self.hashes:
                with path.open('rb') as stream: self.hashes[path] = hashlib.file_digest(stream, 'sha256').hexdigest()
            return self.hashes[path]
        return SourceVerifier.digest(self, path)

    def marker(self, path, stack=None):
        path = self.scope.resolve(path, must_exist=True)
        record = read(path)
        self.check(portable_keys(record.get('outputs_sha256', {})), 'Completion keys must be canonical relative POSIX paths.')
        return SourceVerifier.marker(self, path, stack)

    def image_aggregation(self, directory, manifest, selected_sha, role):
        return SourceVerifier.image_aggregation(self, directory, manifest, selected_sha, role)

    def prediction_chunks(self, directory, plan, manifest, images):
        """Bind saved numeric output to exact identity keys; never access pixels."""
        pieces = []
        for start in range(0, len(manifest), 256):
            part = manifest.iloc[start:start + 256]; path = directory / f'images_{start:06d}.npz'
            self.digest(path)
            with np.load(path, allow_pickle=False) as chunk:
                values = chunk['features']; key = plan_fingerprint({'plan': plan, 'start': start, 'identities': part[IDENTITY].to_dict('records')})
                self.check(str(chunk['fingerprint'].item()) == key and values.shape == (len(part), 9)
                    and str(chunk['features_sha256'].item()) == hashlib.sha256(values.tobytes()).hexdigest(), 'Prediction chunk identity/bytes differ.')
                self.check(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
                    and np.allclose(values[:, 1:].sum(axis=1), 1., atol=1e-5), 'Invalid cached prediction probabilities.')
                pieces.append(values)
        values = np.concatenate(pieces)
        self.check(np.allclose(values[:, 0], images.direct_probability, atol=1e-7, rtol=0), 'Image CSV differs from completed numeric prediction chunks.')

    def frozen_plan(self, directory, name):
        plan = read(directory / name)
        if not all(portable_keys(plan[field]) for field in ('input_sha256', 'code_sha256')):
            raise ValueError('Frozen input/code keys must be C-project-relative POSIX, without aliases.')
        self.digest(directory / name)
        return SourceVerifier.frozen_plan(self, directory, name)

    def data(self):
        for name, sha in PINS.items():
            self.binding(self.output / 'data' / name, sha, 'Original partition changed: ' + name)
        self.marker(self.output / 'data/data_complete.json')
        base = pd.read_csv(self.output / 'data/base_training_manifest.csv', low_memory=False)
        fit = base.loc[base.study_role.eq('fit')].copy()
        selection = pd.read_csv(self.output / 'data/model_selection_manifest.csv', low_memory=False)
        test = base.loc[base.original_fold.eq(0)].copy()
        self.check(len(fit) == 15491 and len(selection) == 3837 and fit.original_fold.isin([2, 3, 4]).all(), 'Original fitting/selection identities changed.')
        roles = [fit, selection, pd.read_csv(self.output / 'data/calibration_manifest.csv'),
            pd.read_csv(self.output / 'data/scored_manifest.csv'), test]
        for i, left in enumerate(roles):
            for right in roles[:i]:
                for key in ('split_group_id', 'lesion_id', 'sha256', 'image_id'):
                    self.check(not set(left[key]) & set(right[key]), 'Known identity crosses study roles: ' + key)
                def patients(frame):
                    return {(str(r.source), str(r.patient_id).strip()) for r in frame.itertuples()
                        if not pd.isna(r.patient_id) and str(r.patient_id).strip().lower() not in {'', 'none', 'nan', 'unknown', 'null'}}
                self.check(not patients(left) & patients(right), 'Known patient crosses study roles.')
        original_plan = read(ORIGIN / 'experiment_plan.json')
        for name in ('baseline_verification.json', 'natural_canonical_scores.csv'):
            old = ORIGIN / 'baseline' / name
            self.binding(self.output / 'baseline' / name, original_plan['input_sha256'][old.relative_to(ROOT).as_posix()], 'Natural reference cache changed.')
        return {'train': fit, 'val': selection, 'test': test}

    def policies(self, fitting):
        frame, _, weights, probabilities = recompute_allocation(fitting)
        weights, probabilities = weights['control'], probabilities['control']
        schedules = {}
        proofs = read(self.output / 'prepared_sampling_proofs.json'); self.digest(self.output / 'prepared_sampling_proofs.json')
        for seed in SEEDS:
            paths = [self.output / 'policies' / f'{arm}_{seed}.json' for arm in ('control', *CANDIDATES)]
            self.check(len({self.digest(p) for p in paths}) == 1, 'Control and both candidate schedules differ.')
            policy = read(paths[0])
            self.check(policy['version'] == 1 and policy['kind'] == 'source_class_patient_lesion_photo'
                and policy['positive_fraction'] == .25, 'Sampling family changed.')
            self.check(policy['content_sha256'] == object_sha({k: v for k, v in policy.items() if k != 'content_sha256'}), 'Policy content digest differs.')
            self.check(policy['metadata_sha256'] == object_sha(frame[list(META)].to_dict('records')), 'Policy fitting identity digest differs.')
            self.check([(x['source'], x['image_id']) for x in policy['images']] == list(zip(frame.source, frame.image_id)), 'Policy image order differs.')
            self.compare(weights, policy['source_probabilities_given_class'], 'Independent class/source masses.')
            self.check(np.allclose([x['expected_probability'] for x in policy['images']], probabilities, rtol=0, atol=1e-15), 'Policy image masses differ.')
            age = float(pd.to_numeric(fitting.age_approx, errors='coerce').median())
            self.check(policy['metadata_age_median'] == age, 'Metadata normalization median is not fitting-only.')
            schedules[seed] = {}
            for stage, epochs, offset in [('head', 2, 0), ('finetune', 4, 1000003)]:
                spec = policy['stages'][stage]
                expected = scheduled_indices(frame, probabilities, weights, seed + offset, epochs * 4000)
                self.check(spec['seed'] == seed + offset and spec['epochs'] == epochs and spec['batch_size'] == 4
                    and spec['steps_per_epoch'] == 1000, 'Stage seed/budget changed.')
                self.check(np.array_equal(spec['draw_indices'], expected), 'Fixed V1 image draws do not reproduce.')
                schedules[seed][stage] = expected
            self.compare({'all_draws_identical': True, 'policy_sha256': self.digest(paths[0]),
                'stage_draws': {'head': 8000, 'finetune': 16000}}, proofs[str(seed)], 'Preparation schedule proof differs.')
        self.frame, self.schedules = frame, schedules
        return schedules

    def preparation(self):
        expected = self.data(); self.policies(expected['train'])
        preflight = read(self.output / 'preflight_reference.json'); self.digest(self.output / 'preflight_reference.json')
        self.check(preflight['kind'] == 'scoped_external_completed_preflight' and preflight['new_full_verifier_run'] is False
            and preflight['all_historical_bound_hashes_rechecked'] is False, 'Narrow preflight reuse scope differs.')
        for name, sha in preflight['checked_sha256'].items(): self.binding(ROOT / canonical_relative(name), sha, 'Narrow baseline provenance changed.')
        baseline = read(self.output / 'baseline/baseline_verification.json')
        self.check(baseline['checkpoint_sha256'] == 'c12d7156bef7dc8c9752052a34de37f0d89cbf18a397804a7edeb2aa91a6774f'
            and baseline['released_v0_1']['same_as_current_baseline'] is False, 'Natural/current reference conflated with archived release.')
        natural_run = ROOT / baseline['baseline_run']
        baseline_bindings = {row['file']: row['sha256'] for row in baseline['verified_artifact_bindings']}
        for name in ('run_config.json', 'metadata_schema.json', 'train_split.csv', 'val_split.csv'):
            path = natural_run / name
            self.binding(path, baseline_bindings[path.relative_to(ROOT).as_posix()], 'Natural clean lineage/recipe metadata changed.')
        natural_config = read(natural_run / 'run_config.json')
        self.check(natural_config['weights'] == 'imagenet' and natural_config['warm_start_model'] is None
            and natural_config['finalization_mode'] == 'none', 'Natural reference historical initialization changed.')
        path = self.output / 'seed_42/control/external_control.json'
        external = read(path); self.digest(path)
        minimal = {'control_reuse': {'reference_sha256': self.digest(path)}, 'runtime': external['runtime']}
        control = self.reused_control(self.output / 'seed_42', expected, minimal)
        self.check(control['selected']['sha256'] == CONTROL_SHA, 'Unexpected reused selected checkpoint.')
        self.binding(ROOT / 'train_multitask.py', TRAINER_SHA, 'Original trainer changed.')
        return expected, {'control_checkpoint_sha256': CONTROL_SHA, 'fit_images': len(expected['train']),
            'selection_images': len(expected['val']), 'schedule_seeds': list(SEEDS), 'new_training_runs': 0,
            'known_identity_separation_checked': True, 'complete_patient_independence_claimed': False}

    def software_evidence(self):
        SourceVerifier.software_evidence(self)
        software = read(self.output / 'software_verification.json')
        self.check(all(row.get('log') in software['logs_sha256'] for row in software['checks']), 'Software check lacks a bound log.')
        for name, sha in software.get('reporting_source_sha256', {}).items(): self.binding(ROOT / canonical_relative(name), sha, 'Reporting source changed.')
        for name, sha in software.get('attempt_records_sha256', {}).items(): self.binding(self.output / canonical_relative(name), sha, 'Software attempt changed.')

    def audit_evidence(self):
        """Recompute every reported diagnostic point estimate without images."""
        self.marker(AUDIT / 'analysis_complete.json')
        plan = read(AUDIT / 'audit_plan.json'); result = read(AUDIT / 'analysis.json')
        self.check(plan['model_sha256'] == CONTROL_SHA and plan['fixed_threshold'] == THRESHOLD
            and plan['protected_or_outer_data_used'] is False and plan['training_started'] is False, 'Diagnostic scope/model changed.')
        for field in ('input_sha256', 'code_sha256'):
            for name, sha in plan[field].items(): self.binding(ROOT / canonical_relative(name), sha, 'Diagnostic input/source changed.')
        self.check(result['fixed_threshold'] == THRESHOLD and result['status'] == 'complete', 'Diagnostic threshold/status differs.')
        original_fit = pd.read_csv(ORIGIN / 'audit/fit_manifest.csv', low_memory=False)
        manifests = {role: pd.read_csv(AUDIT / f'{role}_manifest.csv', low_memory=False) for role in ('fit', 'selection')}
        self.same_rows(manifests['fit'], original_fit, IDENTITY, 'Fit audit identities changed.', ['source', 'image_id'])
        self.same_rows(manifests['selection'], pd.read_csv(ORIGIN / 'data/model_selection_manifest.csv', low_memory=False), IDENTITY,
            'Selection audit identities changed.', ['source', 'image_id'])
        frame, _, weights, probabilities = recompute_allocation(original_fit)
        draws = np.concatenate([scheduled_indices(frame, probabilities['control'], weights['control'], 42, 8000),
            scheduled_indices(frame, probabilities['control'], weights['control'], 1000045, 16000)[:12000]])
        counts = np.bincount(draws, minlength=len(frame)); exposure = frame.assign(selected_checkpoint_image_draws=counts)
        for unit in ('lesion', 'group'):
            key = 'lesion_id' if unit == 'lesion' else 'split_group_id'
            exposure[f'selected_checkpoint_{unit}_draws'] = exposure.groupby(key).selected_checkpoint_image_draws.transform('sum')
        columns = ['source', 'image_id', 'selected_checkpoint_image_draws', 'selected_checkpoint_lesion_draws', 'selected_checkpoint_group_draws']
        self.same_rows(manifests['fit'], exposure, columns, 'Selected-checkpoint exposure prefix differs.', ['source', 'image_id'])
        cached = {}
        for role, manifest in manifests.items():
            directory = AUDIT / role; marker = read(directory / 'inference_complete.json'); inf = read(directory / 'inference_plan.json')
            self.check(marker['status'] == 'complete' and marker['plan_fingerprint'] == plan_fingerprint(inf), 'Incomplete diagnostic cache.')
            self.check(inf['model_sha256'] == CONTROL_SHA and inf['role'] == role and inf['images'] == len(manifest)
                and inf['training'] is False and inf['protected_data_used'] is False and inf['recipe'] == plan['inference']
                and inf['tensorflow_version'] == '2.21.0' and inf['keras_version'] == '3.15.1', 'Diagnostic inference recipe/role differs.')
            self.binding(AUDIT / 'audit_plan.json', inf['audit_plan_sha256'], 'Inference audit plan differs.')
            self.binding(AUDIT / 'preparation_complete.json', inf['preparation_complete_sha256'], 'Inference preparation differs.')
            self.binding(AUDIT / f'{role}_manifest.csv', inf['manifest_sha256'], 'Inference manifest differs.')
            images = pd.read_csv(directory / 'image_predictions.csv', low_memory=False)
            lesions = pd.read_csv(directory / 'predictions.csv', low_memory=False)
            self.same_rows(images, manifest, IDENTITY, 'Diagnostic cached image identity differs.', ['source', 'image_id'])
            self.prediction_chunks(directory, inf, manifest, images)
            self.same_rows(lesions, manifest[['source', 'lesion_id', 'split_group_id', 'target', 'diagnosis']].drop_duplicates(),
                ['source', 'lesion_id', 'split_group_id', 'target', 'diagnosis'], 'Diagnostic lesion identities differ.')
            expected = canonical_probabilities(images); actual = lesions.set_index('lesion_id').direct_probability.reindex(expected.index)
            self.check(np.allclose(actual, expected, atol=1e-7, rtol=0), 'Diagnostic lesion aggregation differs.')
            if role == 'fit':
                self.same_rows(images, exposure, columns, 'Prediction image exposure differs.', ['source', 'image_id'])
                self.same_rows(lesions, exposure[['lesion_id', 'selected_checkpoint_lesion_draws', 'selected_checkpoint_group_draws']].drop_duplicates(),
                    ['lesion_id', 'selected_checkpoint_lesion_draws', 'selected_checkpoint_group_draws'], 'Prediction lesion exposure differs.')
            cached[role] = {'image': images, 'recorded_lesion': lesions}
        for unit in ('image', 'recorded_lesion'):
            fit, selection = cached['fit'][unit], cached['selection'][unit]
            column = 'selected_checkpoint_image_draws' if unit == 'image' else 'selected_checkpoint_lesion_draws'
            cohorts = {'all_fit': fit, 'drawn_group_fit': fit.loc[fit.selected_checkpoint_group_draws.gt(0)],
                'never_drawn_group_fit': fit.loc[fit.selected_checkpoint_group_draws.eq(0)], 'selection': selection,
                'directly_drawn_unit_fit': fit.loc[fit[column].gt(0)], 'never_drawn_unit_fit': fit.loc[fit[column].eq(0)]}
            for name, rows in cohorts.items():
                actual = {'overall': diagnostic_metrics(rows), 'standardized': standardized_metrics(rows),
                    'by_source': {s: diagnostic_metrics(g) for s, g in rows.groupby('source')},
                    'by_source_class': [{'source': s, 'target': int(t), **diagnostic_metrics(g)} for (s, t), g in rows.groupby(['source', 'target'])]}
                self.compare(actual, result['by_unit'][unit]['cohorts'][name], 'Independent diagnostic point statistics.')
            if unit == 'recorded_lesion':
                for name, interval in result['by_unit'][unit]['bootstrap_selection_minus_fit'].items():
                    first, second = standardized_metrics(cohorts[name]), standardized_metrics(selection)
                    if first is None or second is None:
                        self.check(interval == {'status': 'insufficient_source_class_support', 'replicates': 0}, 'Unsupported standardized interval reported.')
                    else:
                        self.check(interval['replicates_requested'] == 1000 and interval['direction'] == 'selection_minus_fit', 'Diagnostic bootstrap recipe changed.')
                        for key in first: self.compare(second[key] - first[key], interval['metrics'][key]['point'], 'Diagnostic gap point differs.')
        aug = AUDIT / 'augmentation'; marker = read(aug / 'audit_complete.json'); self.digest(aug / 'audit_complete.json')
        self.check(marker['status'] == 'complete' and marker['training_only'] is True and marker['scored_or_calibration_data_used'] is False
            and marker['model_training'] is False and marker['model_predictions'] is False, 'Augmentation audit scope changed.')
        for field in ('inputs_sha256', 'outputs_sha256', 'code_sha256'):
            for name, sha in marker[field].items(): self.binding(ROOT / canonical_relative(name), sha, 'Augmentation evidence changed.')
        aug_result = read(aug / 'audit_results.json'); probe = pd.read_csv(aug / 'paired_contrast_range_probe.csv')
        sample = pd.read_csv(aug / 'sample.csv')
        self.check(len(sample) == 48 and set(sample.image_id) <= set(original_fit.image_id), 'Augmentation sample is not fixed fitting-only.')
        for stage, rows in probe.groupby('stage'):
            self.compare({'mean_absolute_difference': float(rows.mean_absolute_difference.mean()),
                'mean_changed_channel_fraction': float(rows.changed_channel_fraction.mean()), 'total_views': len(rows),
                'views_with_any_difference': int(rows.max_absolute_difference.gt(0).sum())}, aug_result['paired_range_probe'][stage], 'Paired range probe summary differs.')
        norm = aug_result['normalization']; observed = np.asarray(norm['actual_outputs']); target = np.asarray(norm['expected_outputs'])
        self.compare(float(np.abs(observed - target).max()), norm['correct_chain_max_absolute_error'], 'Normalization arithmetic differs.')
        self.check(norm['normalization_correction_needed'] is False and norm['correct_chain_max_absolute_error'] < .01
            and aug_result['whole_sequential_max_error'] == 0 and aug_result['whole_sequential_replay_checks'] == 48, 'Normalization or layerwise replay audit failed.')
        review = aug / 'visual_review.json'
        if review.exists(): self.digest(review)
        return {'fixed_model_sha256': CONTROL_SHA, 'fixed_threshold': THRESHOLD, 'same_inference_point_metrics_recomputed': True,
            'exposure_draws': len(draws), 'normalization_already_correct': True, 'augmentation_probe_points_recomputed': True,
            'bootstrap_intervals_independently_rerun': False}

    def verify_plan(self, plan):
        self.check(plan['contrast_candidates'] == CANDIDATES and plan['pilot_seed'] == 42
            and plan['conditional_repeat_seeds'] == [137, 314] and plan['maximum_new_training_runs'] == 6, 'Candidate count/seed budget differs.')
        for arm, strength in CANDIDATES.items():
            self.check(valid_recipe(plan['contrast_recipes'][arm], strength), 'Frozen treatment recipe changed.')
        self.check(plan['budget_per_run'] == {'head_epochs': 2, 'fine_epochs': 4, 'microbatches_per_epoch': 1000,
            'batch_size': 4, 'accumulation': 4, 'image_draws': 24000, 'nominal_optimizer_updates': 1500}, 'Frozen training budget changed.')
        self.check(plan['storage']['training_root'] == TRAINING_ROOT_WINDOWS and plan['storage']['metadata_root'] == self.output.relative_to(ROOT).as_posix()
            and plan['storage']['delete_historical_or_current_artifacts'] is False, 'Storage scope changed.')
        self.check(plan['test_inference'] is False and plan['independent_confirmation_eligible'] is False
            and plan['automatic_promotion'] is False, 'Forbidden confirmation/promotion.')
        self.check(plan['inference'] == {'batch_size': 4, 'image_size': 300, 'views': 1, 'tta_scheme': 'd4_v2',
            'metadata_policy': 'unknown', 'aggregation': 'sigmoid_mean_clipped_logit', 'changed': False}, 'Frozen inference recipe changed.')
        old = read(ORIGIN / 'experiment_plan.json')
        path_arguments = {'--manifest', '--fold-assignments', '--output-root', '--sampling-policy-file'}
        for seed in SEEDS:
            original = arguments_map(old['arguments'][str(seed)]['control'])
            for arm in ('control', *CANDIDATES):
                args = arguments_map(plan['arguments'][str(seed)][arm])
                comparable = {k: v for k, v in args.items() if k not in path_arguments | {'--contrast-strength'}}
                self.check(comparable == {k: v for k, v in original.items() if k not in path_arguments}, 'Frozen CLI changed an unrelated factor.')
                self.check(('--contrast-strength' not in args) if arm == 'control' else args.get('--contrast-strength') == str(CANDIDATES[arm]), 'Frozen CLI treatment differs.')
                expected_paths = {'--manifest': self.output / 'data/base_training_manifest.csv', '--fold-assignments': self.output / 'data/study_folds.csv',
                    '--output-root': self.scope.training_directory(seed, arm) / 'training', '--sampling-policy-file': self.output / 'policies' / f'{arm}_{seed}.json'}
                for key, expected in expected_paths.items(): self.check(self.scope.resolve(args[key]) == expected.resolve(), 'Frozen CLI path scope differs.')
        hypothesis_path = self.scope.resolve(plan['audit_evidence'], must_exist=True)
        evidence = read(hypothesis_path); self.digest(hypothesis_path)
        self.check(evidence.get('fitting_diagnostic_complete') is True and evidence.get('protected_outcomes_used') is False
            and evidence['hypothesis'] == plan['hypothesis'], 'Hypothesis lacks completed fitting-only evidence.')
        for name, sha in evidence['inputs_sha256'].items(): self.binding(self.scope.resolve(name), sha, 'Hypothesis evidence changed.')
        self.check(instant(evidence.get('completed_at_utc', evidence.get('created_at_utc', plan['preregistered_at']))) <= instant(plan['preregistered_at']), 'Hypothesis evidence postdates registration.')
        self.software_evidence()

    def training(self, directory, expected, plan_at, policy_path):
        directory = self.scope.resolve(directory)
        if directory.is_relative_to(ROOT):
            return SourceVerifier.training(self, directory, expected, plan_at, policy_path)
        seed = int(directory.parent.name.split('_')[1]); arm = directory.name
        meta = self.output / f'seed_{seed}' / arm
        record_path = meta / 'external_training_record.json'
        record = read(record_path); self.digest(record_path)
        actual = self.scope.verify_training_record(record)
        self.check(actual['seed'] == seed and actual['arm'] == arm, 'D record seed/arm differs.')
        for name, sha in actual['outputs_sha256'].items(): self.binding(directory / name, sha, 'D completed output changed.')
        run = self.scope.resolve(actual['run_directory'], must_exist=True)
        selected_record = read(meta / 'selection.json'); self.digest(meta / 'selection.json')
        self.check(selected_record == read(directory / 'selection.json') and selected_record['calibration_or_scoring_used'] is False, 'C/D checkpoint selection differs.')
        selected = selected_record['selected']; self.check(self.scope.resolve(selected['checkpoint']).parent == run, 'Selected model escapes its completed run.')
        self.binding(self.scope.resolve(selected['checkpoint']), selected['sha256'], 'Selected checkpoint bytes changed.')
        config = read(run / 'run_config.json')
        self.check(config['seed'] == seed and config['weights'] == 'imagenet' and config['warm_start_model'] is None
            and config['finalization_mode'] == 'none', 'Historical initialization or incorrect seed.')
        self.check(config['checkpoint_metric'] == 'lesion_operating' and config['selection_score'] == 'direct'
            and config['minimum_operating_recall'] == .95, 'Checkpoint criterion changed.')
        self.binding(policy_path, config['sampling_policy_file_sha256'], 'Actual training policy differs.')
        self.check(self.scope.resolve(config['sampling_policy_file']) == policy_path.resolve(), 'Configured policy path differs.')
        for role, rows in expected.items():
            self.same_rows(pd.read_csv(run / f'{role}_split.csv', low_memory=False), rows, IDENTITY, 'Actual run split differs.', ['source', 'image_id'])
        attempts = self.attempts(meta / 'training.attempts.json'); self.digest(meta / 'training.log')
        self.check(instant(plan_at) <= min(instant(a['started_at']) for a in attempts), 'Training preceded freeze.')
        self.check(max(instant(a['finished_at']) for a in attempts if a['status'] == 'complete') <= instant(read(directory / 'training_complete.json')['completed_at']), 'D completion predates successful training.')
        history = pd.read_csv(run / 'training_history.csv')
        self.check(len(history) == 6 and np.isfinite(history.val_operating_score).all(), 'Incomplete/nonfinite history.')
        best = history.iloc[int(np.argmax(history.val_operating_score.to_numpy()))]
        self.check(best.stage == selected['stage'] and int(best.epoch) + 1 == selected['epoch_one_based']
            and math.isclose(float(best.val_operating_score), selected['score'], abs_tol=1e-12), 'Selected checkpoint violates earliest maximum rule.')
        budgets = []
        for stage, epochs in [('head', 2), ('finetune', 4)]:
            budget = read(run / f'sampling_budget_{stage}.json'); rows = history.loc[history.stage.eq(stage)]
            self.check(len(rows) == epochs and budget['epochs'] == epochs and budget['microbatches'] == epochs * 1000
                and budget['image_draws'] == epochs * 4000 and budget['nominal_optimizer_updates'] == epochs * 250, 'Run exceeded or undershot frozen budget.')
            self.check(0 <= budget['optimizer_updates'] <= budget['nominal_optimizer_updates']
                and budget['optimizer_update_shortfall'] == budget['nominal_optimizer_updates'] - budget['optimizer_updates'], 'Optimizer budget counter differs.')
            self.check(rows.iloc[-1].consumed_train_microbatches == budget['microbatches']
                and rows.iloc[-1].applied_optimizer_updates == budget['optimizer_updates'], 'Actual epoch counters differ.')
            budgets.append(budget)
        exposure = read(run / 'sampling_exposure_consumed.json')
        draws = np.concatenate(list(self.schedules[seed].values())); seen = self.frame.iloc[draws]
        self.check(exposure['draws'] == 24000 and Counter(zip(seen.source, seen.target)) == Counter({(r['source'], r['target']): r['draws'] for r in exposure['class_source']}), 'Consumed source/class exposure changed.')
        return {'run': run, 'config': config, 'selected': selected, 'budgets': budgets, 'attempts': attempts,
            'initialization': read(run / 'model_initialization.json'), 'meta': meta}

    def treatment(self, trained, arm):
        config = trained['config']
        if arm == 'control':
            self.check(not TREATMENT & set(config), 'Control unexpectedly has contrast treatment.')
            return
        strength = CANDIDATES[arm]
        self.check(config.get('contrast_strength') == strength and valid_recipe(config.get('contrast_correction', {}), strength), 'Run treatment differs.')
        self.binding(ROOT / 'train_contrast_correction.py', config['contrast_adapter_sha256'], 'Adapter hash changed.')
        self.check(config['contrast_original_trainer_sha256'] == TRAINER_SHA, 'Original trainer treatment binding differs.')
        proof = read(trained['run'] / 'contrast_treatment_audit.json')
        self.check(proof['recipe'] == config['contrast_correction'] and proof['all_variable_bytes_and_rng_preserved'] is True
            and proof['only_declared_model_config_fields_changed'] is True and proof['initial_fingerprint_before'] == proof['initial_fingerprint_after'] == trained['initialization']['sha256']
            == config['expected_initialization_sha256'] == proof['expected_initialization_sha256'], 'In-place model/RNG preservation proof differs.')
        before, after = proof['original_contrast_config'], proof['corrected_contrast_config']
        expected = dict(before, factor=[strength, strength], value_range=[0., 1.])
        self.check(after == expected and before['factor'] == [0., .18] and before['value_range'] == [0., 255.], 'Layer config includes an undeclared change.')

    def winner(self, training, plan):
        pair = self.output / 'seed_42'; value = read(pair / 'winner.json'); self.digest(pair / 'winner.json')
        selected = {arm: training[arm]['selected'] for arm in CANDIDATES}
        winner = choose_winner(selected)
        self.check(value['winner_arm'] == winner and value['contrast_strength'] == CANDIDATES[winner]
            and value['calibration_or_scoring_used'] is False, 'Pilot winner is not the fixed inner-only maximum.')
        self.check(len(value['candidates']) == 2 and {row['arm'] for row in value['candidates']} == set(CANDIDATES), 'Winner omits an attempted candidate.')
        for row in value['candidates']:
            arm = row['arm']; self.check(row['selected'] == selected[arm] and row['contrast_strength'] == CANDIDATES[arm], 'Winner candidate record differs.')
            self.binding(pair / arm / 'selection.json', row['selection_sha256'], 'Winner selection input changed.')
            self.check(max(instant(a['finished_at']) for a in training[arm]['attempts'] if a['status'] == 'complete') <= instant(value['selected_at']), 'Winner chosen before both pilot runs completed.')
        return value

    def seed_result(self, seed, plan, expected, pilot_winner=None):
        pair = self.output / f'seed_{seed}'; self.marker(pair / 'pair_complete.json')
        report = read(pair / 'report.json')
        self.check(report['seed'] == seed and report['plan_fingerprint'] == plan_fingerprint(plan), 'Report plan/seed differs.')
        control = self.reused_control(pair, expected, plan) if seed == 42 else self.training(
            self.scope.training_directory(seed, 'control'), expected, plan['preregistered_at'], self.output / f'policies/control_{seed}.json')
        arms = list(CANDIDATES) if seed == 42 else [pilot_winner['winner_arm']]
        candidates = {arm: self.training(self.scope.training_directory(seed, arm), expected, plan['preregistered_at'],
            self.output / f'policies/{arm}_{seed}.json') for arm in arms}
        initial = read(pair / 'matched_initialization.json')
        self.check(initial['identical'] is True and initial['initialization'] == control['initialization'] and initial['matched_arms'] == arms, 'Matched initialization record differs.')
        self.treatment(control, 'control')
        for arm, trained in candidates.items():
            self.treatment(trained, arm)
            self.check(matching_configs(control['config'], trained['config']), 'Candidate changed an unplanned training factor.')
            self.check(trained['initialization'] == control['initialization'] and read(trained['run'] / 'metadata_schema.json') == read(control['run'] / 'metadata_schema.json'), 'Matched initial values/RNG or metadata differ.')
            expectation_path = pair / arm / 'initialization_expectation.json'; expectation = read(expectation_path); self.digest(expectation_path)
            self.check(expectation['seed'] == seed and expectation['arm'] == arm and expectation['plan_fingerprint'] == plan_fingerprint(plan)
                and expectation['checked_before_candidate_training'] is True and expectation['expected_initialization_sha256'] == control['initialization']['sha256'], 'Candidate pre-update initialization expectation differs.')
            bound = expectation['control_initialization']; self.scope.verify_binding(bound)
            self.check(self.scope.resolve(bound) == control['run'] / 'model_initialization.json', 'Initializer expectation came from another control.')
        winner = self.winner(candidates, plan) if seed == 42 else pilot_winner
        arm = winner['winner_arm']; training = {'control': control, 'candidate': candidates[arm]}
        alias = read(pair / 'candidate/selected_treatment.json')
        self.check(alias == {'arm': arm, 'contrast_strength': CANDIDATES[arm],
            'selection_sha256': self.digest(pair / arm / 'selection.json'), 'pilot_winner_fingerprint': plan_fingerprint(winner),
            'calibration_or_scoring_used': False}, 'Winner alias differs from frozen pilot treatment.')
        self.check(read(pair / 'candidate/selection.json') == read(pair / arm / 'selection.json'), 'Aliased checkpoint differs.')
        self.check(report['winner_arm'] == arm and report['contrast_strength'] == CANDIDATES[arm]
            and report['attempted_candidate_arms'] == arms, 'Report treatment/attempt coverage differs.')
        for candidate in CANDIDATES:
            self.check(not any((pair / candidate / role).exists() for role in ('calibration', 'scoring')), 'Nonaliased/runner-up outer inference exists.')
        gate = read(pair / 'inner_selection_gate.json'); passed = selection_gate(control['selected'], training['candidate']['selected'])
        self.check(gate['passed'] == passed == report['inner_selection_gate_passed'] and report['outer_evaluation_skipped'] == (not passed), 'Inner gate differs.')
        self.compare({'control_score': control['selected']['score'], 'candidate_score': training['candidate']['selected']['score'],
            'selected_candidate_stage': training['candidate']['selected']['stage'], 'selected_candidate_epoch': training['candidate']['selected']['epoch_one_based'],
            'calibration_or_scoring_used': False}, gate, 'Inner gate evidence differs.')
        self.compare(gate, report['selection_gate'], 'Report inner gate differs.')
        for role in training:
            source = control['origin'] if seed == 42 and role == 'control' else pair / role
            self.binding(source / 'selection.json', gate[f'{role}_selection_sha256'], 'Inner gate selection bytes differ.')
        self.check(instant(winner['selected_at']) <= instant(gate['evaluated_at']), 'Inner gate predates pilot winner freeze.')
        result = {'inner_selection_gate_passed': passed, 'outer_evaluation_skipped': not passed, 'winner_arm': arm,
            'training': {name: {'selected': tr['selected'], 'budgets': tr['budgets'], 'initialization_sha256': tr['initialization']['sha256'],
                'reused': name == 'control' and seed == 42} for name, tr in {'control': control, **candidates}.items()}}
        if passed:
            for role in (('candidate',) if seed == 42 else ('control', 'candidate')):
                attempts = self.attempts(pair / role / 'calibration.attempts.json')
                self.check(instant(gate['evaluated_at']) <= min(instant(a['started_at']) for a in attempts), 'Calibration preceded the inner gate.')
            result.update(self.score_pair(seed, plan, training, report))
        else:
            self.check(report['pilot_success'] is False and report['comparisons'] == {} and report['bcn_specificity_strictly_higher_vs_control'] is None, 'Unscored candidate reported outer success.')
            self.check(not any(k in report for k in ('scoring', 'calibration', 'thresholds', 'bootstrap')), 'Invented outer metrics.')
            for name in ('frozen_operating_policy.json', 'calibration_scores.csv', 'scoring_scores.csv', 'scored_decisions.csv'):
                self.check(not (pair / name).exists(), 'Inner-rejected pair produced scored artifacts.')
            for role in ('control', 'candidate'):
                self.check(not any((pair / role / n).exists() for n in ('calibration', 'scoring', 'calibration.attempts.json', 'scoring.attempts.json', 'scoring_policy_binding.json')), 'New outer inference ran for inner-rejected pair.')
            result.update(pilot_success=False, comparisons={}, bcn_specificity_strictly_higher_vs_control=None)
        return result, winner

    def descriptive_diagnostics(self, seed, result):
        """Read completed postdecision caches; never fit thresholds or run inference."""
        base = self.output / f'postdecision_selection/seed_{seed}'
        self.marker(base / 'diagnostics_complete.json')
        report = read(base / 'descriptive_report.json'); paired = pd.read_csv(base / 'paired_predictions.csv')
        arms = ('control', 'candidate_018', 'candidate_010') if seed == 42 else ('control', 'candidate')
        manifest_path = self.output / 'data/model_selection_manifest.csv'; manifest = pd.read_csv(manifest_path, low_memory=False)
        self.check(report['scope'] == 'selection-biased descriptive reporting only' and report['decision_feedback'] is False
            and report['thresholds_refitted'] is False and report['thresholds_from_selected_epoch_logs'] is True, 'Postdecision reporting changed decision/threshold policy.')
        self.check(set(report['thresholds']) == set(arms) and report['bootstrap']['requested_replicates'] == 2000
            and report['bootstrap']['seed'] == 20261108 and report['bootstrap']['source_stratified'] is True, 'Descriptive arms/uncertainty recipe differs.')
        for name, sha in report['decision_input_sha256'].items(): self.binding(ROOT / canonical_relative(name), sha, 'Postdecision frozen input changed.')
        for name, sha in report['inference_complete_sha256'].items(): self.binding(ROOT / canonical_relative(name), sha, 'Descriptive inference binding changed.')
        self.same_rows(paired, manifest[KEYS].drop_duplicates(), KEYS, 'Paired descriptive lesion coverage differs.')
        for arm in arms:
            directory = base / arm; self.marker(directory / 'inference_complete.json')
            plan = read(directory / 'inference_plan.json'); marker = read(directory / 'inference_complete.json')
            selected = result['training'][arm if arm != 'candidate' else result['winner_arm']]['selected']
            model = self.scope.resolve(selected['checkpoint'], must_exist=True); run = model.parent
            self.binding(model, selected['sha256'], 'Descriptive checkpoint differs.')
            history = pd.read_csv(run / 'training_history.csv')
            row = history.loc[history.stage.eq(selected['stage']) & (history.epoch + 1).eq(selected['epoch_one_based'])].iloc[0]
            threshold = float(row.val_lesion_threshold)
            self.check(plan['model_sha256'] == selected['sha256'] and plan['selected'] == selected
                and plan['decision_input_sha256'] == report['decision_input_sha256'] and plan['scope'] == 'postdecision_inner_selection_only'
                and plan['logged_selection_threshold'] == threshold == report['thresholds'][arm]
                and plan['threshold_refitted'] is False and plan['decision_feedback'] is False
                and plan['calibration_scored_test_hiba_access'] is False and plan['study_role'] == 'model_selection', 'Descriptive cache is not bound to the frozen decision/logged threshold.')
            self.check(marker['plan_fingerprint'] == plan_fingerprint(plan) and marker['decision_feedback'] is False
                and marker['new_inference'] == (not (seed == 42 and arm == 'control')), 'Descriptive completion binding differs.')
            self.check(plan['batch_size'] == 4 and plan['image_size'] == 300 and plan['views'] == 1 and plan['clip'] == 1e-6
                and plan['direct_aggregation'] == 'sigmoid_mean_clipped_logit' and plan['mixed_precision_policy'] == 'mixed_float16'
                and plan['tensorflow_version'] == '2.21.0' and plan['keras_version'] == '3.15.1', 'Descriptive inference recipe differs.')
            self.binding(manifest_path, plan['manifest_sha256'], 'Descriptive manifest changed.')
            self.binding(run / 'run_config.json', plan['run_config_sha256'], 'Descriptive run config changed.')
            self.binding(run / 'metadata_schema.json', plan['metadata_schema_sha256'], 'Descriptive preprocessing metadata changed.')
            images = pd.read_csv(directory / 'image_predictions.csv', low_memory=False)
            lesions = pd.read_csv(directory / 'predictions.csv', low_memory=False)
            self.same_rows(images, manifest, IDENTITY, 'Descriptive full image coverage differs.', ['source', 'image_id'])
            self.same_rows(lesions, manifest[KEYS].drop_duplicates(), KEYS, 'Descriptive lesion coverage differs.')
            probabilities = canonical_probabilities(images)
            self.check(np.allclose(lesions.set_index('lesion_id').direct_probability.reindex(probabilities.index), probabilities, atol=1e-7, rtol=0), 'Descriptive canonical aggregation differs.')
            self.same_rows(lesions[KEYS + ['direct_probability']].rename(columns={'direct_probability': arm}), paired, KEYS + [arm], 'Paired report probabilities differ.')
            if seed == 42 and arm == 'control':
                reuse = read(directory / 'reused_cache.json')
                self.check(reuse['new_inference'] is False and reuse['model_sha256'] == CONTROL_SHA
                    and self.scope.resolve(reuse['source_directory']) == (AUDIT / 'selection').resolve(), 'Wrong reused fit-audit selection cache.')
                self.binding(AUDIT / 'selection/inference_complete.json', reuse['inference_complete_sha256'], 'Reused control diagnostic completion changed.')
                for filename in ('image_predictions.csv', 'predictions.csv'):
                    self.binding(AUDIT / 'selection' / filename, reuse['files_sha256'][filename], 'Original fit-audit control cache changed.')
                    self.binding(directory / filename, reuse['files_sha256'][filename], 'Control descriptive copy is not byte-identical.')
            else:
                self.prediction_chunks(directory, plan, manifest, images)
            self.check(instant(read(self.output / 'study_complete.json')['completed_at']) <= instant(marker['completed_at']), 'Descriptive inference completed before final decision.')
        for label, rows in [('ALL', paired), *list(paired.groupby('source'))]:
            for arm in arms:
                self.compare(point_metrics(rows.target, rows[arm], report['thresholds'][arm]), report['slices'][label]['metrics'][arm], 'Independent descriptive point metrics differ.')
        return {'all_attempted_arms_verified': list(arms), 'point_metrics_independently_recomputed': True,
            'control_cache_identity_verified': seed == 42, 'bootstrap_intervals_independently_rerun': False}

    def run(self):
        expected, prep = self.preparation()
        plan = self.frozen_plan(self.output, 'experiment_plan.json'); self.verify_plan(plan)
        self.marker(self.output / 'study_complete.json')
        completed = read(self.output / 'study_result.json'); self.digest(self.output / 'study_result.json')
        pilot, winner = self.seed_result(42, plan, expected)
        results = {'42': pilot}; authorized = pilot['pilot_success']; seeds = list(SEEDS) if authorized else [42]
        self.check(completed['completed_seeds'] == seeds and completed['unattempted_seeds'] == [s for s in SEEDS if s not in seeds], 'Conditional seeds differ.')
        for seed in seeds[1:]:
            results[str(seed)], _ = self.seed_result(seed, plan, expected, winner)
            earliest = min(instant(a['started_at']) for a in read(self.output / f'seed_{seed}/control/training.attempts.json')['attempts'])
            self.check(instant(read(self.output / 'seed_42/pair_complete.json')['completed_at']) <= earliest, 'Repeat started before fully accepted pilot.')
        unscored = [s for s in seeds if results[str(s)]['outer_evaluation_skipped']]
        self.check(completed['unscored_seeds'] == unscored, 'Unscored disclosure differs.')
        if not authorized or unscored:
            self.check(completed['decision']['accepted'] is False, 'Failed pilot/repeat accepted.')
        else:
            comparisons = {}
            for reference in ('control', 'natural_reference'):
                values = [results[str(s)]['comparisons'][reference] for s in seeds]
                reduction = float(np.mean([x['false_positive_reduction_fraction'] for x in values]))
                checks = {'every_seed_sensitivity_and_source_limits': all(x['gates']['scoring_sensitivity_at_least_95_percent'] and x['gates']['all_source_regression_limits_pass'] for x in values),
                    'every_seed_no_extra_misses_and_higher_accuracies': all(x['gates']['no_additional_total_false_negatives'] and x['gates']['overall_accuracy_strictly_higher'] and x['gates']['balanced_accuracy_strictly_higher'] for x in values),
                    'mean_paired_false_positive_reduction_at_least_20_percent': reduction >= .20 - 1e-12,
                    'every_seed_bootstrap_specificity_lower_bound_positive': all(read(self.output / f'seed_{s}/report.json')['bootstrap']['comparisons'][reference]['specificity_change']['lower_95'] > 0 for s in seeds)}
                comparisons[reference] = {'checks': checks, 'passed': all(checks.values()), 'mean_paired_false_positive_reduction': reduction}
            self.compare(comparisons, completed['decision']['comparisons'], 'Repeated-seed acceptance differs.')
            original = all(x['passed'] for x in comparisons.values()); bcn = all(results[str(s)]['bcn_specificity_strictly_higher_vs_control'] for s in seeds)
            self.check(completed['decision']['accepted'] == (original and bcn) == completed['decision']['robust_development_success'], 'Robust/BCN final decision differs.')
        expected_arms = {(42, a) for a in CANDIDATES} | ({(s, a) for s in SEEDS[1:] for a in ('control', winner['winner_arm'])} if authorized else set())
        runs = list(self.scope.roots['training'].glob('seed_*/*/training/run_*'))
        actual_arms = {(int(p.parents[2].name.split('_')[1]), p.parents[1].name) for p in runs}
        self.check(actual_arms == expected_arms and len(runs) == len(expected_arms) <= 6, 'New training count/arms exceed plan.')
        if not authorized:
            self.check(not any((self.output / f'seed_{s}').exists() for s in SEEDS[1:]), 'Repeat metadata created after failed pilot.')
        self.check(completed['runner_up_scored'] is False and completed['independent_confirmation'] is False
            and completed['automatic_promotion'] is False and completed['winner_arm'] == winner['winner_arm'], 'Unsupported confirmation, fallback or promotion.')
        audit = self.audit_evidence()
        for seed in seeds: results[str(seed)]['postdecision_descriptive_verification'] = self.descriptive_diagnostics(seed, results[str(seed)])
        return {'preparation': prep, 'seeds': results, 'completed_seeds': seeds, 'unscored_seeds': unscored,
            'diagnostic_audit': audit, 'new_training_runs': len(runs), 'repeats_authorized_by_recomputed_primary_gates': authorized}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    modes = parser.add_mutually_exclusive_group(); modes.add_argument('--prepare', action='store_true'); modes.add_argument('--frozen-plan', action='store_true'); modes.add_argument('--diagnostics', action='store_true')
    args = parser.parse_args(); verifier = ContrastVerifier(args.output)
    destination = AUDIT / 'independent_verification.json' if args.diagnostics else verifier.output / ('preparation_verification.json' if args.prepare else 'frozen_plan_verification.json' if args.frozen_plan else 'verification.json')
    if destination.exists(): raise SystemExit('Preserve the existing verification before rerunning.')
    result = {}
    try:
        if args.diagnostics: result = verifier.audit_evidence()
        elif args.prepare: _, result = verifier.preparation()
        elif args.frozen_plan:
            _, result = verifier.preparation(); plan = verifier.frozen_plan(verifier.output, 'experiment_plan.json'); verifier.verify_plan(plan)
        else: result = verifier.run()
    except Exception as error:
        verifier.issues.append(f'Verification stopped: {type(error).__name__}: {error}')
    verifier.digest(Path(__file__)); verifier.digest(ROOT / 'test_verify_contrast_correction_study.py')
    project = {}; training = []
    for path, sha in sorted(verifier.hashes.items()):
        reference = verifier.scope.locator(path)
        if reference['storage_root'] == 'project': project[reference['relative_path']] = sha
        else: training.append({**reference, 'sha256': sha})
    result.update(verified_at=datetime.now(timezone.utc).isoformat(), status='passed' if not verifier.issues else 'failed',
        checks_performed=verifier.checks, artifact_hashes_checked=len(verifier.hashes), completion_markers_checked=len(verifier.markers),
        checked_sha256=project, checked_training_bindings=training, issues=verifier.issues,
        limitations=['Reused development evaluation is not independent clinical confirmation.',
            'Known identities grouped; missing patient identifiers prevent full independence certification.',
            'Bootstrap settings and bound intervals checked; bootstrap intervals are not independently rerun.',
            'Saved initialization/configuration proofs verified; model training is not replayed.'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks_performed', 'artifact_hashes_checked', 'issues')}, indent=2))
    if verifier.issues: raise SystemExit(1)


if __name__ == '__main__': main()
