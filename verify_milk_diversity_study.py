"""Independent MILK study verification; no trainer/sampler import or inference.

Reconstructs the V1 reference and V3 substitution from saved metadata. Reads
bytes only to verify hashes, including the explicitly authorized new MILK
fitting images and quality sheets; never displays protected images.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, META,
    PINS, NATURAL_SHA, IDENTITY, read, local, instant, object_sha,
    fit_metadata, recompute_allocation, scheduled_indices, quota)
from verify_bcn_border_study import BCNBorderVerifier, plan_fingerprint
from verify_positive_tail_study_postrun import selection_gate
from verify_controlled_error_study import aggregate_raw, point_metrics, KEYS

DEFAULT = ROOT / 'artifacts/milk_diversity_20261107'
SOURCE = 'MILK10k'
STAGES = {'head': (2, 0), 'finetune': (4, 1000003)}
CONFIG_PATHS = {'manifest', 'fold_assignments', 'output_root', 'sampling_policy_file', 'sampling_policy_file_sha256'}


def portable_binding_keys(bindings):
    """Frozen plans are executed by Linux's literal ROOT / key contract."""
    for name in bindings:
        if not isinstance(name, str) or not name or '\\' in name or ':' in name:
            return False
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or path.as_posix() != name or name == '.':
            return False
    return True


def matching_configs(control, candidate):
    """Data/policy paths are the only permitted run-config difference."""
    if control.get('diagnosis_loss_weight') != .25 or candidate.get('diagnosis_loss_weight') != .25:
        return False
    return {k: v for k, v in control.items() if k not in CONFIG_PATHS} == {
        k: v for k, v in candidate.items() if k not in CONFIG_PATHS}


def diagnostic_recipe(plan, checkpoint_sha, logged_threshold):
    return (plan.get('scope') == 'postdecision_inner_selection_only' and plan.get('model_sha256') == checkpoint_sha
        and plan.get('study_role') == 'model_selection' and plan.get('logged_selection_threshold') == logged_threshold
        and plan.get('threshold_refitted') is False and plan.get('decision_feedback') is False
        and plan.get('calibration_scored_test_hiba_access') is False and plan.get('views') == 1
        and plan.get('image_size') == 300 and plan.get('batch_size') == 4
        and plan.get('direct_aggregation') == 'sigmoid_mean_clipped_logit' and plan.get('clip') == 1e-6
        and plan.get('mixed_precision_policy') == 'mixed_float16')


def reconstruct_substitution(base, augmented, old_draws, stage_seed):
    """Independent algorithm from the frozen experimental specification."""
    base, augmented = fit_metadata(base), fit_metadata(augmented)
    positions_by_key = {(str(r.source), str(r.image_id)): i for i, r in enumerate(augmented.itertuples())}
    base_positions = np.asarray([positions_by_key[(str(r.source), str(r.image_id))] for r in base.itertuples()])
    old = np.asarray(old_draws, dtype=np.int64)
    selected = base.iloc[old].reset_index(drop=True)
    draws = base_positions[old].copy()
    expected = np.bincount(draws, minlength=len(augmented)).astype(float)
    milk = augmented.loc[augmented.source.eq(SOURCE)]
    if milk.empty or milk.patient_id.notna().any() or not milk.diagnosis_label_available.eq(1).all():
        raise ValueError('MILK pool must contain supported diagnoses and explicitly missing patients.')
    rng = np.random.default_rng(stage_seed + 2000003)
    quota_rows = []
    for target in (0, 1):
        all_positions = np.flatnonzero(selected.target.to_numpy() == target)
        if len(all_positions) % 4:
            raise ValueError('Binary stage budget is not divisible by four.')
        supported = selected.loc[selected.target.eq(target) & selected.diagnosis_label_available.eq(1)]
        strata = sorted((str(s), str(d)) for s, d in supported.groupby(['source', 'diagnosis']).groups)
        counts = np.asarray([int((supported.source.eq(s) & supported.diagnosis.eq(d)).sum()) for s, d in strata])
        if counts.sum() < len(all_positions) // 4:
            raise ValueError('Insufficient supported replacement positions.')
        allocations = quota(counts / counts.sum(), len(all_positions) // 4)
        for (source, diagnosis), count, replace_count in zip(strata, counts, allocations):
            positions = supported.index[supported.source.eq(source) & supported.diagnosis.eq(diagnosis)].to_numpy()
            pool = milk.loc[milk.diagnosis.eq(diagnosis)]
            if pool.empty or replace_count > count:
                raise ValueError('Missing diagnosis pool or impossible replacement quota.')
            lesion_counts = pool.groupby('lesion_id').size().to_dict()
            probabilities = np.asarray([1 / len(lesion_counts) / lesion_counts[x] for x in pool.lesion_id])
            chosen = np.sort(rng.choice(positions, size=int(replace_count), replace=False))
            draws[chosen] = rng.choice(pool.index.to_numpy(), size=int(replace_count), replace=True, p=probabilities)
            expected -= np.bincount(base_positions[old[positions]], minlength=len(augmented)) * (replace_count / count)
            expected[pool.index] += replace_count * probabilities
            quota_rows.append({'target': target, 'original_source': source, 'diagnosis': diagnosis,
                'control_draws': int(count), 'replacement_draws': int(replace_count),
                'replacement_positions_sha256': object_sha(chosen.tolist()),
                'supported_class_draws': int(counts.sum()),
                'unsupported_class_draws': int(len(all_positions) - counts.sum())})
    return draws, quota_rows, expected


class MilkVerifier(BCNBorderVerifier):
    def __init__(self, output=DEFAULT):
        super().__init__(output)

    def frozen_plan(self, directory, name):
        plan = read(Path(directory) / name)
        if not all(portable_binding_keys(plan[field]) for field in ('input_sha256', 'code_sha256')):
            raise ValueError('Frozen binding keys must be canonical project-relative POSIX paths for Linux execution.')
        return super().frozen_plan(directory, name)

    def digest(self, path):
        path = Path(path).resolve()
        allowed = path.is_relative_to((self.output / 'images').resolve()) or path.is_relative_to((self.output / 'quality/contact_sheets').resolve())
        if allowed and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            if path not in self.hashes:
                with path.open('rb') as stream:
                    self.hashes[path] = hashlib.file_digest(stream, 'sha256').hexdigest()
            return self.hashes[path]
        return SourceVerifier.digest(self, path)

    def marker(self, path, stack=None):
        path = Path(path).resolve()
        if path == (self.output / 'quality/quality_complete.json').resolve():
            if path not in self.markers:
                self.markers.add(path); self.digest(path)
                for name, sha in read(path)['outputs_sha256'].items():
                    target = local(name)
                    self.check(target.is_relative_to(path.parent), 'Quality completion output escapes reviewed directory.')
                    self.binding(target, sha, 'Quality completion output changed.')
            return
        return super().marker(path, stack)

    def image_aggregation(self, directory, manifest, selected_sha, role):
        return SourceVerifier.image_aggregation(self, directory, manifest, selected_sha, role)

    def quality(self):
        directory = self.output / 'quality'
        marker = read(directory / 'quality_complete.json')
        self.digest(directory / 'quality_complete.json')
        self.check(marker.get('status') == 'complete', 'Quality review has not completed.')
        self.check(marker.get('protected_outcomes_used') is False and marker.get('patient_independence_certified') is False, 'Quality review scope overclaimed.')
        for field in ('inputs_sha256', 'outputs_sha256', 'code_sha256'):
            for name, sha in marker[field].items():
                self.binding(local(name), sha, 'MILK quality provenance changed: ' + name)
        plan = read(directory / 'quality_plan.json')
        self.check(plan.get('training_only_data_preparation') is True, 'Quality filtering was not fitting-only.')
        for name, sha in plan['inputs_sha256'].items():
            self.binding(local(name), sha, 'Quality predeclared input changed.')
        overlap = ROOT / 'artifacts/additional_data_20261107/image_overlap/independent_image_verification.json'
        checked = read(overlap); self.digest(overlap)
        self.check(checked['status'] == 'passed' and checked['issues'] == [], 'Independent image screen failed.')
        for name, sha in checked['inputs_sha256'].items():
            self.binding(local(name), sha, 'Previously verified image-overlap evidence changed.')
        eligible = pd.read_csv(directory / 'eligible_training_manifest.csv', low_memory=False)
        self.check(eligible.source.eq(SOURCE).all() and eligible.study_role.eq('fit').all(), 'MILK non-fitting rows.')
        self.check(eligible.patient_id.isna().all() and eligible.patient_identity_missing.eq(1).all(), 'Missing patient identity was invented.')
        self.check(not eligible.image_id.duplicated().any() and not eligible.lesion_id.duplicated().any(), 'MILK duplicate lesion/image.')
        self.check(eligible.diagnosis_label_available.eq(1).all() and eligible.target.eq(eligible.diagnosis.eq('MEL').astype(int)).all(), 'MILK explicit targets or auxiliary mask differ.')
        self.check(eligible.original_diagnosis_full.str.contains('metastas', case=False, na=False).sum() == 0, 'Metastatic melanoma entered primary-lesion pilot.')
        self.check(eligible.original_image_manipulation.eq('instrument only').all() and eligible.diagnosis_method.eq('histopathology').all(), 'Unreviewed image alteration or diagnosis standard entered MILK.')
        self.check(pd.to_numeric(eligible.original_binary_label).eq(eligible.target).all() and pd.to_numeric(eligible.original_auxiliary_mask).eq(1).all(), 'Original explicit labels were changed.')
        ledger = pd.read_csv(directory / 'quality_review_ledger.csv', low_memory=False).fillna('')
        expected_ids = set()
        for row in ledger.itertuples():
            is_eligible = (str(row.image_screened_priority).lower() == 'true' and row.image_manipulation_x == 'instrument only'
                and row.diagnosis_full != 'Melanoma metastasis' and row.proposed_auxiliary_diagnosis in {'AK', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCC', 'VASC'}
                and float(row.proposed_auxiliary_mask) == 1 and not row.technical_failure)
            self.check(is_eligible == (str(row.pilot_eligible).lower() == 'true'), 'Quality selection changed the predeclared metadata/technical rule.')
            if is_eligible:
                expected_ids.add(row.isic_id)
        self.check(expected_ids == set(eligible.image_id), 'Eligible MILK set differs from independent screening rule.')
        image_bindings = marker['extracted_image_sha256']
        self.check(set(image_bindings) == set(eligible.image_id), 'Extracted-image identity coverage differs.')
        for row in eligible.itertuples():
            path = local(row.image_path)
            expected = (self.output / 'images' / (str(row.image_id) + '.jpg')).resolve()
            self.check(path == expected, 'MILK image path escapes authorized extracted fitting directory.')
            self.check(row.sha256 == image_bindings[row.image_id], 'Extracted image metadata hash differs.')
            self.binding(path, row.sha256, 'Unmodified MILK fitting bytes changed.')
        return eligible, marker

    def data(self):
        for name, sha in PINS.items():
            self.binding(self.output / 'data' / name, sha, 'Pinned original partition changed: ' + name)
        base = pd.read_csv(self.output / 'data/base_training_manifest.csv', low_memory=False)
        augmented = pd.read_csv(self.output / 'data/augmented_training_manifest.csv', low_memory=False)
        eligible, quality = self.quality()
        additions = augmented.loc[augmented.source.eq(SOURCE)].copy()
        self.same_rows(augmented.loc[augmented.source.ne(SOURCE)], base, list(base.columns), 'Original rows unchanged in augmented manifest.', ['source', 'image_id'])
        self.same_rows(additions, eligible.assign(original_fold=2), list(eligible.columns), 'Only quality-eligible MILK rows appended.', ['source', 'image_id'])
        self.check(additions.original_fold.eq(2).all(), 'MILK additions must be fitting-fold2 only.')
        folds = pd.read_csv(self.output / 'data/study_folds.csv')
        new_folds = pd.read_csv(self.output / 'data/augmented_study_folds.csv')
        self.same_rows(new_folds.loc[~new_folds.split_group_id.isin(additions.split_group_id)], folds, list(folds.columns), 'Original study folds changed.', ['split_group_id'])
        milk_folds = new_folds.loc[new_folds.split_group_id.isin(additions.split_group_id)]
        self.check(set(milk_folds.split_group_id) == set(additions.split_group_id) and milk_folds.fold.eq(2).all()
            and not new_folds.split_group_id.duplicated().any(), 'MILK fold membership differs.')
        fitting = base.loc[base.study_role.eq('fit')].copy()
        candidate_fit = augmented.loc[augmented.study_role.eq('fit')].copy()
        selection = pd.read_csv(self.output / 'data/model_selection_manifest.csv', low_memory=False)
        roles = [candidate_fit, selection, pd.read_csv(self.output / 'data/calibration_manifest.csv', low_memory=False),
            pd.read_csv(self.output / 'data/scored_manifest.csv', low_memory=False), base.loc[base.original_fold.eq(0)]]
        for i, left in enumerate(roles):
            for right in roles[:i]:
                for key in ('split_group_id', 'lesion_id', 'sha256', 'image_id'):
                    self.check(not set(left[key]) & set(right[key]), 'Known partition overlap: ' + key)
                def patients(rows):
                    return {(str(r.source), str(r.patient_id).strip()) for r in rows.itertuples()
                        if not pd.isna(r.patient_id) and str(r.patient_id).strip().lower() not in {'', 'none', 'nan', 'null', 'unknown'}}
                self.check(not patients(left) & patients(right), 'Known patients cross study roles.')
        self.marker(self.output / 'data/data_complete.json')
        return {'control': {'train': fitting, 'val': selection, 'test': roles[-1]},
            'candidate': {'train': candidate_fit, 'val': selection, 'test': roles[-1]}}, quality

    def verify_policies(self, seed, base_fit, candidate_fit):
        base, _, weights, probabilities = recompute_allocation(base_fit)
        augmented = fit_metadata(candidate_fit)
        control = read(self.output / f'policies/control_{seed}.json')
        candidate = read(self.output / f'policies/candidate_{seed}.json')
        expected_counts = np.zeros(len(augmented))
        outputs = {'control': {}, 'candidate': {}}
        for arm, frame, policy in (('control', base, control), ('candidate', augmented, candidate)):
            self.digest(self.output / f'policies/{arm}_{seed}.json')
            self.check(policy['content_sha256'] == object_sha({k: v for k, v in policy.items() if k != 'content_sha256'}), 'Policy content hash differs.')
            self.check(policy['metadata_sha256'] == object_sha(frame[list(META)].to_dict('records')), 'Policy metadata binding differs.')
            self.check(policy['positive_fraction'] == .25 and set(policy['stages']) == set(STAGES), 'Policy classes/stages changed.')
            self.check([(x['source'], x['image_id']) for x in policy['images']] == list(zip(frame.source, frame.image_id)), 'Policy image order differs.')
        self.check(control['version'] == 1 and control['kind'] == 'source_class_patient_lesion_photo', 'Reference is not unchanged V1.')
        self.compare(weights['control'], control['source_probabilities_given_class'], 'Reference source weights.')
        self.check(np.allclose([x['expected_probability'] for x in control['images']], probabilities['control'], rtol=0, atol=1e-15), 'Reference expected exposures differ.')
        self.check(candidate['version'] == 3 and candidate['kind'] == 'milk_diagnosis_matched_substitution_v1'
            and candidate['milk_replacement_fraction_each_binary_class'] == .25 and candidate['replacement_seed_offset'] == 2000003, 'MILK intervention changed.')
        self.check(candidate['base_policy_content_sha256'] == control['content_sha256'] and candidate['base_metadata_sha256'] == control['metadata_sha256'], 'MILK lost exact reference-policy binding.')
        self.compare(weights['control'], candidate['base_source_probabilities_given_class'], 'MILK base probabilities changed.')
        self.check(candidate['metadata_age_median'] == control['metadata_age_median'], 'Metadata normalization changed.')
        for stage, (epochs, offset) in STAGES.items():
            total, stage_seed = epochs * 4000, seed + offset
            original_draws = scheduled_indices(base, probabilities['control'], weights['control'], stage_seed, total)
            new_draws, quota_rows, expectation = reconstruct_substitution(base, augmented, original_draws, stage_seed)
            expected_counts += expectation
            for arm, policy, draws in (('control', control, original_draws), ('candidate', candidate, new_draws)):
                spec = policy['stages'][stage]
                self.check(spec['epochs'] == epochs and spec['steps_per_epoch'] == 1000 and spec['batch_size'] == 4 and spec['seed'] == stage_seed, 'Stage budget or RNG seed changed.')
                self.check(spec['draw_indices'] == draws.tolist(), 'Independent exact draw schedule differs: ' + arm + '/' + stage)
                outputs[arm][stage] = draws
            spec = candidate['stages'][stage]
            new_rows, old_rows = augmented.iloc[new_draws].reset_index(drop=True), base.iloc[original_draws].reset_index(drop=True)
            replaced = new_rows.source.eq(SOURCE).to_numpy()
            self.check(np.array_equal(new_rows[['target', 'diagnosis', 'diagnosis_label_available']], old_rows[['target', 'diagnosis', 'diagnosis_label_available']]), 'Class/diagnosis position changed.')
            self.check(np.array_equal(new_rows.loc[~replaced, ['source', 'image_id']], old_rows.loc[~replaced, ['source', 'image_id']]), 'An unreplaced base identity changed.')
            for target in (0, 1):
                self.check(int((replaced & old_rows.target.eq(target).to_numpy()).sum()) == int(old_rows.target.eq(target).sum()) // 4, 'MILK class substitution is not exactly25%.')
            self.compare(quota_rows, spec['replacement_quotas'], 'Independent replacement quota/position bindings.')
            self.check(spec['replacement_seed'] == stage_seed + 2000003 and spec['control_draw_indices_sha256'] == object_sha(original_draws.tolist())
                and spec['replacement_positions_sha256'] == object_sha(np.flatnonzero(replaced).tolist())
                and spec['unsupported_draws_unchanged'] == int(old_rows.diagnosis_label_available.eq(0).sum()), 'Substitution provenance differs.')
        self.check(np.allclose([x['expected_probability'] for x in candidate['images']], expected_counts / 24000, atol=1e-15, rtol=0), 'Conditional expected MILK exposure differs.')
        return outputs, {'control': base, 'candidate': augmented}

    def preparation(self):
        self.preflight()
        expected, quality = self.data()
        schedule = {}
        for seed in (42, 137, 314):
            draws, frames = self.verify_policies(seed, expected['control']['train'], expected['candidate']['train'])
            schedule[str(seed)] = {arm: {stage: len(d) for stage, d in values.items()} for arm, values in draws.items()}
        record = read(self.output / 'seed_42/control/external_control.json')
        for name, sha in record['files_sha256'].items():
            self.binding(local(name), sha, 'Cached clean-control artifact changed.')
        self.check(record['selected']['sha256'] == '4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f'
            and record['new_training'] is False and record['new_inference'] is False, 'Unplanned control/checkpoint reuse.')
        self.digest(self.output / 'seed_42/control/external_control.json')
        self.binding(self.output / 'baseline/natural_canonical_scores.csv', self.digest(ORIGIN / 'baseline/natural_canonical_scores.csv'), 'Natural canonical cache changed.')
        self.check(read(self.output / 'baseline/baseline_verification.json')['checkpoint_sha256'] == NATURAL_SHA, 'Natural clean lineage changed.')
        self.digest(self.output / 'baseline/baseline_verification.json')
        return expected, {'quality_completed': True, 'eligible_milk_images': len(frames['candidate']) - len(frames['control']),
            'independently_reconstructed_schedules': schedule, 'complete_patient_independence_claimed': False}

    def sampling(self, seed, frame, weights, probabilities, training):
        expected = self.expected_splits
        draws, frames = self.verify_policies(seed, expected['control']['train'], expected['candidate']['train'])
        results = {}
        for arm in ('control', 'candidate'):
            sampled = frames[arm].iloc[np.concatenate(list(draws[arm].values()))]
            exposure = read(training[arm]['run'] / 'sampling_exposure_consumed.json')
            counts = Counter(zip(sampled.source, sampled.target))
            self.check(dict(counts) == {(x['source'], x['target']): x['draws'] for x in exposure['class_source']}
                and exposure['draws'] == 24000, 'Consumed MILK exposure differs from independent schedule.')
            self.check(exposure['patient_units']['visited'] == sampled.patient_unit.nunique()
                and exposure['lesion_units']['visited'] == sampled.groupby(['source', 'lesion_id']).ngroups, 'Consumed unit counts differ.')
            results[arm] = {'draws': exposure['draws'], 'class_source': exposure['class_source'], 'patient_units': exposure['patient_units'], 'lesion_units': exposure['lesion_units']}
        return results

    def software_evidence(self):
        SourceVerifier.software_evidence(self)
        record = read(self.output / 'software_verification.json')
        self.check(all(x.get('log') in record['logs_sha256'] for x in record['checks']), 'Checked software log missing.')
        for name, sha in record.get('reporting_source_sha256', {}).items():
            self.binding(ROOT / name, sha, 'Reporting source changed after verification.')
        for name, sha in record.get('attempt_records_sha256', {}).items():
            path = (self.output / name).resolve()
            if self.check(path.is_relative_to(self.output), 'Software attempt escapes output.'):
                self.binding(path, sha, 'Software attempt record changed.')

    def seed(self, seed, plan, frame=None, weights=None, probabilities=None, expected_splits=None):
        pair = self.output / f'seed_{seed}'
        report = read(pair / 'report.json')
        self.check(report['seed'] == seed and report['plan_fingerprint'] == plan_fingerprint(plan), 'Pair plan/seed differs.')
        training = {arm: self.reused_control(pair, self.expected_splits[arm], plan) if seed == 42 and arm == 'control' else
            self.training(pair / arm, self.expected_splits[arm], plan['preregistered_at'], self.output / f'policies/{arm}_{seed}.json')
            for arm in ('control', 'candidate')}
        initial = read(pair / 'matched_initialization.json')
        self.check(training['control']['initialization'] == training['candidate']['initialization'] == initial['initialization'], 'Full initial model/RNG fingerprint differs.')
        self.check(read(training['control']['run'] / 'metadata_schema.json') == read(training['candidate']['run'] / 'metadata_schema.json'), 'Matched unknown-metadata schema differs.')
        self.check(matching_configs(training['control']['config'], training['candidate']['config']), 'Changed a training factor other than data/policy paths.')
        for arm, tr in training.items():
            self.check(tr['config']['seed'] == seed and tr['config']['diagnosis_loss_weight'] == .25, 'Seed or auxiliary weight changed.')
            self.check(read(self.output / f'policies/{arm}_{seed}.json')['metadata_age_median'] == read(tr['run'] / 'metadata_schema.json')['age_median'], 'Policy metadata median differs.')
        gate = read(pair / 'inner_selection_gate.json'); self.digest(pair / 'inner_selection_gate.json')
        selected = {arm: training[arm]['selected'] for arm in training}
        passed = selection_gate(selected['control'], selected['candidate'])
        self.check(passed == gate['passed'] == report['inner_selection_gate_passed'], 'Strict inner eligibility gate differs.')
        self.compare({'control_score': selected['control']['score'], 'candidate_score': selected['candidate']['score'],
            'selected_candidate_stage': selected['candidate']['stage'], 'selected_candidate_epoch': selected['candidate']['epoch_one_based'],
            'calibration_or_scoring_used': False}, gate, 'Independent selection gate.')
        for arm in training:
            directory = training[arm].get('origin', pair / arm)
            self.binding(directory / 'selection.json', gate[f'{arm}_selection_sha256'], 'Inner gate selection input changed.')
            self.check(max(instant(x['finished_at']) for x in training[arm]['attempts'] if x.get('status') == 'complete') <= instant(gate['evaluated_at']), 'Inner gate preceded training completion.')
        self.compare(gate, report['selection_gate'], 'Reported inner gate differs.')
        result = {'inner_selection_gate_passed': passed, 'outer_evaluation_skipped': not passed,
            'training': {arm: {'selected': tr['selected'], 'budgets': tr['budgets'], 'initialization_sha256': tr['initialization']['sha256'],
                'reused': seed == 42 and arm == 'control'} for arm, tr in training.items()},
            'sampling': self.sampling(seed, None, None, None, training)}
        self.check(report['outer_evaluation_skipped'] == (not passed), 'Outer gate disclosure differs.')
        if not passed:
            self.check(report['pilot_success'] is False and report['comparisons'] == {}, 'Inner-rejected pair claimed outer success.')
            self.check(not any(key in report for key in ('scoring', 'calibration', 'thresholds', 'bootstrap')), 'Unscored pair invented outer metrics.')
            for name in ('frozen_operating_policy.json', 'calibration_scores.csv', 'scoring_scores.csv', 'scored_decisions.csv'):
                self.check(not (pair / name).exists(), 'Failed inner gate produced outer artifacts.')
            for arm in ('control', 'candidate'):
                for name in ('calibration', 'scoring', 'calibration.attempts.json', 'scoring.attempts.json', 'scoring_policy_binding.json'):
                    self.check(not (pair / arm / name).exists(), 'Fresh outer inference followed a failed inner gate.')
            self.check(report.get('bcn_specificity_strictly_higher_vs_control') is None, 'Unscored BCN gate must be undefined.')
            result.update(pilot_success=False, comparisons={}, bcn_specificity_strictly_higher_vs_control=None)
        else:
            for arm in (('candidate',) if seed == 42 else ('control', 'candidate')):
                attempts = self.attempts(pair / arm / 'calibration.attempts.json')
                self.check(instant(gate['evaluated_at']) <= min(instant(x['started_at']) for x in attempts), 'Fresh calibration preceded eligibility.')
            result.update(self.score_pair(seed, plan, training, report))
        return result

    def verify_plan(self, plan):
        self.check(all(portable_binding_keys(plan[field]) for field in ('input_sha256', 'code_sha256')), 'Frozen binding paths are not portable to Linux.')
        self.check(plan['pilot_seed'] == 42 and plan['conditional_repeat_seeds'] == [137, 314]
            and plan['maximum_new_training_runs'] == 5, 'Candidate/seed bound changed.')
        self.check(plan['test_inference'] is False and plan['independent_confirmation_eligible'] is False and plan['automatic_promotion'] is False, 'Development-only scope exceeded.')
        self.check(plan['sampling_policy']['version'] == 3 and plan['sampling_policy']['kind'] == 'milk_diagnosis_matched_substitution_v1'
            and plan['sampling_policy']['fraction_each_binary_class'] == .25
            and plan['diagnosis_loss_weights'] == {'control': .25, 'candidate': .25}, 'Registered single-factor intervention differs.')
        self.compare({'head_epochs': 2, 'fine_epochs': 4, 'microbatches_per_epoch': 1000, 'batch_size': 4,
            'accumulation': 4, 'image_draws': 24000, 'nominal_optimizer_updates': 1500}, plan['budget_per_run'], 'Training budget changed.')
        self.check(instant(read(self.output / 'quality/quality_complete.json')['completed_at_utc']) <= instant(plan['preregistered_at']), 'Quality review followed registration.')
        self.check(instant(read(self.output / 'preparation_verification.json')['verified_at']) <= instant(plan['preregistered_at']), 'Independent preparation followed registration.')
        reference = read(ORIGIN / 'experiment_plan.json')
        self.check(plan['runtime'] == reference['runtime'], 'Cached control and fresh candidate runtimes differ.')
        for seed in (42, 137, 314):
            for arm in ('control', 'candidate'):
                args = plan['arguments'][str(seed)][arm]
                expected = reference['arguments'][str(seed)][arm].copy()
                # Historical candidate had a different data weighting policy. Its
                # argument schema is otherwise the matched original recipe.
                for flag, file in [('--manifest', 'base_training_manifest.csv' if arm == 'control' else 'augmented_training_manifest.csv'),
                    ('--fold-assignments', 'study_folds.csv' if arm == 'control' else 'augmented_study_folds.csv')]:
                    self.check(local(args[args.index(flag) + 1]) == (self.output / 'data' / file).resolve(), 'Registered data path differs.')
                for flag in ('--manifest', '--fold-assignments', '--output-root', '--sampling-policy-file'):
                    expected[expected.index(flag) + 1] = args[args.index(flag) + 1]
                self.check(args == expected, 'Registered arguments change an unplanned factor.')

    def diagnostics(self, seed, result):
        """Replay only saved inner descriptive results after the immutable decision."""
        directory = self.output / f'postdecision_selection/seed_{seed}'
        self.marker(directory / 'diagnostics_complete.json')
        report = read(directory / 'descriptive_report.json')
        self.check(report['seed'] == seed and report['decision_feedback'] is False and report['thresholds_refitted'] is False
            and report['thresholds_from_selected_epoch_logs'] is True, 'Postdecision descriptive scope/threshold changed.')
        pairs = pd.read_csv(directory / 'paired_predictions.csv')
        manifest_path = self.output / 'data/model_selection_manifest.csv'
        manifest = pd.read_csv(manifest_path, low_memory=False)
        self.same_rows(pairs, manifest[KEYS].drop_duplicates(), KEYS, 'Descriptive paired lesion coverage.')
        thresholds = {}
        for arm in ('control', 'candidate'):
            raw_dir = directory / arm
            self.marker(raw_dir / 'inference_complete.json')
            plan = read(raw_dir / 'inference_plan.json')
            run_dir = ORIGIN / 'seed_42/control' if seed == 42 and arm == 'control' else self.output / f'seed_{seed}/{arm}'
            tr = self.training_cache[run_dir.resolve()]
            selected = tr['selected']
            history = pd.read_csv(tr['run'] / 'training_history.csv')
            row = history.loc[history.stage.eq(selected['stage']) & (history.epoch + 1).eq(selected['epoch_one_based'])]
            self.check(len(row) == 1, 'Descriptive selected epoch is ambiguous.')
            threshold = float(row.iloc[0].val_lesion_threshold); thresholds[arm] = threshold
            self.check(diagnostic_recipe(plan, selected['sha256'], threshold), 'Postdecision checkpoint/recipe/threshold changed.')
            self.check(plan['seed'] == seed and plan['images'] == len(manifest), 'Descriptive seed/image count differs.')
            self.binding(manifest_path, plan['manifest_sha256'], 'Descriptive manifest changed.')
            self.binding(tr['run'] / 'run_config.json', plan['run_config_sha256'], 'Descriptive model config changed.')
            self.binding(tr['run'] / 'metadata_schema.json', plan['metadata_schema_sha256'], 'Descriptive metadata normalization changed.')
            for bindings in (plan['decision_input_sha256'], report['decision_input_sha256'], report['inference_complete_sha256']):
                for name, sha in bindings.items():
                    self.binding(local(name), sha, 'Descriptive decision or inference completion changed.')
            self.check(set(map(local, plan['decision_input_sha256'])) == {(self.output / f'{name}.json').resolve()
                for name in ('study_complete', 'study_result', 'experiment_plan')}, 'Descriptive decision coverage differs.')
            marker = read(raw_dir / 'inference_complete.json')
            self.check(instant(marker['completed_at']) >= instant(read(self.output / 'study_complete.json')['completed_at']), 'Descriptive completion preceded study decision.')
            for name, sha in plan['code_sha256'].items():
                self.binding(ROOT / name, sha, 'Descriptive source changed.')
                self.binding(raw_dir / 'code_snapshot' / name, sha, 'Descriptive frozen source snapshot changed.')
            images = pd.read_csv(raw_dir / 'image_predictions.csv')
            raw = pd.read_csv(raw_dir / 'predictions.csv')
            self.same_rows(images, manifest, IDENTITY, 'Descriptive exact inner image identity.', ['source', 'image_id'])
            self.same_rows(raw, manifest[KEYS].drop_duplicates(), KEYS, 'Descriptive exact inner lesion identity.')
            self.check(images.study_role.eq('model_selection').all(), 'Descriptive non-selection image used.')
            recomputed = raw.merge(aggregate_raw(images), on=KEYS, validate='one_to_one', how='outer')
            self.check(len(recomputed) == len(raw) and np.allclose(recomputed.direct_probability, recomputed.recomputed_probability, rtol=0, atol=3e-7), 'Descriptive canonical logit aggregation differs.')
            aligned = pairs.merge(raw[KEYS + ['direct_probability']], on=KEYS, validate='one_to_one')
            self.check(len(aligned) == len(pairs) and np.array_equal(aligned[arm], aligned.direct_probability), 'Descriptive paired arm alignment differs.')
        self.compare(thresholds, report['thresholds'], 'Descriptive thresholds differ from frozen epoch logs.')
        labels = [('ALL', pairs), *list(pairs.groupby('source', sort=True))]
        self.check(set(report['slices']) == {label for label, _ in labels}, 'Descriptive source coverage differs.')
        for label, rows in labels:
            for arm in ('control', 'candidate'):
                self.compare(point_metrics(rows.target, rows[arm], thresholds[arm]), report['slices'][label]['metrics'][arm], 'Independent descriptive point metrics: ' + str(label) + '/' + arm)
        self.check(report['bootstrap']['seed'] == 20261107 and report['bootstrap']['requested_replicates'] == 2000
            and report['bootstrap']['unit'] == 'recorded split_group_id', 'Descriptive uncertainty settings changed.')
        return {'point_metrics_independently_recomputed': True, 'thresholds_from_selected_epoch_logs': True,
            'bootstrap_intervals_independently_rerun': False, 'decision_feedback': False}

    def run(self):
        if not (self.output / 'study_complete.json').exists():
            raise ValueError('Study incomplete; final verification cannot be written.')
        # Quality markers use project-relative output bindings and are verified
        # separately; recursively applying the training marker convention is wrong.
        for path in sorted(self.output.rglob('*_complete.json')):
            if not path.is_relative_to(self.output / 'quality'):
                self.marker(path)
        plan = self.frozen_plan(self.output, 'experiment_plan.json')
        self.digest(self.output / 'experiment_plan.json')
        quality_path = (self.output / 'quality/quality_complete.json').resolve()
        quality_inputs = read(self.output / 'study_complete.json')['quality_input_sha256']
        self.check({local(name): sha for name, sha in quality_inputs.items()} == {quality_path: self.digest(quality_path)}, 'Terminal quality input binding differs.')
        self.check({local(name): sha for name, sha in plan['input_sha256'].items()}.get(quality_path) == self.digest(quality_path), 'Frozen quality input binding differs.')
        self.verify_plan(plan)
        self.expected_splits, prep = self.preparation()
        completed = read(self.output / 'study_result.json')
        seeds = [int(x) for x in completed['completed_seeds']]
        self.check(seeds in ([42], [42, 137, 314]), 'Completed seed set violates bounds.')
        results = {str(seed): self.seed(seed, plan) for seed in seeds}
        authorized = results['42']['pilot_success']
        self.check(seeds == ([42, 137, 314] if authorized else [42]), 'Conditional repeat rule violated.')
        self.check(completed['unattempted_seeds'] == ([] if authorized else [137, 314]), 'Unattempted seeds disclosed incorrectly.')
        unscored = [seed for seed in seeds if results[str(seed)]['outer_evaluation_skipped']]
        self.check(completed['unscored_seeds'] == unscored, 'Unscored seed disclosure differs.')
        for seed in unscored:
            results[str(seed)]['postdecision_descriptive_verification'] = self.diagnostics(seed, results[str(seed)])
        if not authorized:
            self.check(completed['decision'].get('accepted') is False, 'Failed pilot accepted.')
            self.check(not (self.output / 'seed_137').exists() and not (self.output / 'seed_314').exists(), 'Repeats launched after failed pilot.')
        elif unscored:
            self.check(completed['decision'].get('accepted') is False and completed['decision'].get('robust_development_success', False) is False, 'Inner-rejected repeat counted as robust gain.')
        else:
            comparisons = {}
            for reference in ('control', 'natural_reference'):
                values = [results[str(seed)]['comparisons'][reference] for seed in seeds]
                reduction = float(np.mean([x['false_positive_reduction_fraction'] for x in values]))
                checks = {'every_seed_sensitivity_and_source_limits': all(x['gates']['scoring_sensitivity_at_least_95_percent'] and x['gates']['all_source_regression_limits_pass'] for x in values),
                    'every_seed_no_extra_misses_and_higher_accuracies': all(x['gates']['no_additional_total_false_negatives'] and x['gates']['overall_accuracy_strictly_higher'] and x['gates']['balanced_accuracy_strictly_higher'] for x in values),
                    'mean_paired_false_positive_reduction_at_least_20_percent': reduction >= .20 - 1e-12,
                    'every_seed_bootstrap_specificity_lower_bound_positive': all(read(self.output / f'seed_{seed}/report.json')['bootstrap']['comparisons'][reference]['specificity_change']['lower_95'] > 0 for seed in seeds)}
                comparisons[reference] = {'checks': checks, 'passed': all(checks.values()), 'mean_paired_false_positive_reduction': reduction}
            self.compare(comparisons, completed['decision']['comparisons'], 'Independent repeated-seed acceptance.')
            original = all(x['passed'] for x in comparisons.values())
            bcn = all(results[str(seed)]['bcn_specificity_strictly_higher_vs_control'] for seed in seeds)
            self.check(completed['decision']['original_robust_development_success'] == original
                and completed['decision']['every_seed_bcn_specificity_strictly_higher'] == bcn
                and completed['decision']['robust_development_success'] == (original and bcn)
                and completed['decision']['accepted'] == (original and bcn), 'Final robust/BCN acceptance differs.')
        runs = list(self.output.glob('seed_*/*/training/run_*'))
        self.check(len(runs) == (5 if authorized else 1) and len(runs) <= 5, 'New training count exceeded bounded plan.')
        self.check(completed['independent_confirmation'] is False and completed['automatic_promotion'] is False, 'Unsupported promotion/confirmation.')
        status = read(self.output / 'status.json'); self.digest(self.output / 'status.json')
        self.check(status['status'] == 'complete' and status['completed_seeds'] == seeds, 'Terminal status differs.')
        self.software_evidence()
        return {'preparation': prep, 'completed_seeds': seeds, 'unscored_seeds': unscored, 'new_training_runs': len(runs),
            'seeds': results, 'repeats_authorized_by_recomputed_primary_gates': authorized}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--frozen-plan', action='store_true')
    args = parser.parse_args()
    verifier = MilkVerifier(args.output)
    destination = verifier.output / ('preparation_verification.json' if args.prepare else 'frozen_plan_verification.json' if args.frozen_plan else 'final_verification.json')
    if destination.exists():
        raise SystemExit('Existing verification is preserved; retain its attempt separately before rerunning.')
    result = {}
    try:
        if args.prepare:
            _, result = verifier.preparation()
        elif args.frozen_plan:
            plan = verifier.frozen_plan(verifier.output, 'experiment_plan.json')
            verifier.verify_plan(plan)
            _, result = verifier.preparation()
            verifier.software_evidence()
        else:
            result = verifier.run()
    except Exception as error:
        verifier.issues.append(f'Verification stopped: {type(error).__name__}: {error}')
    verifier.digest(Path(__file__))
    verifier.digest(ROOT / 'test_verify_milk_diversity_study.py')
    result.update(verified_at=datetime.now(timezone.utc).isoformat(), status='passed' if not verifier.issues else 'failed',
        scope='Independent metadata, byte provenance, exact control/substitution schedules, clean initialization, saved predictions, gates and chronology; no image inference or tuning.',
        checks_performed=verifier.checks, completion_markers_checked=len(verifier.markers), artifact_hashes_checked=len(verifier.hashes),
        checked_sha256={path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(): sha for path, sha in sorted(verifier.hashes.items())},
        issues=verifier.issues, limitations=['Reused development data and adaptive prior experimentation are not independent clinical confirmation.',
            'Missing patient identities and incomplete local image-hash coverage prevent full independence certification.',
            'Saved quality review and overlap checks are bound, not independently re-read visually.',
            'Bootstrap recipe/bindings checked; intervals are not independently rerun.'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks_performed', 'artifact_hashes_checked', 'issues')}, indent=2))
    if verifier.issues:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

