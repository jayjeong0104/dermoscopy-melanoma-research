"""Two fixed contrast repairs, one inner-selected winner, unchanged outer gates.

Only new training artifacts live in the explicitly scoped D experiment root.
Scientific metadata/predictions remain in the C project. No old file is changed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

from artifact_io import save_csv
from compare_model_runs import file_hash
from controlled_sampling import derive_base_source_weights, make_policy, load_policy
from development_evaluation import fit_recall_threshold
from foundation_common import ROOT, fingerprint, save_json
from contrast_storage import ScopedStorage, TRAINING_ROOT_WINDOWS
import train_contrast_correction as adapter
import positive_tail_study as shared
import controlled_error_study as previous
import run_siim_diversity_study as legacy
from siim_diversity_evaluation import summarize_repeats

OUTPUT = ROOT / 'artifacts/contrast_correction_20261108'
ORIGIN = shared.ORIGIN
SEEDS = (42, 137, 314)
CANDIDATES = {'candidate_018': .18, 'candidate_010': .10}
ARMS = shared.ARMS
DATA_FILES = shared.DATA_FILES
CODE = tuple(dict.fromkeys((
    'artifact_io.py', 'checkpoint_lesion_scores.py', 'compare_model_runs.py',
    'controlled_error_sampling.py', 'controlled_error_study.py', 'controlled_sampling.py',
    'converged_probe.py', 'development_evaluation.py', 'evaluate_siim_diversity_gpu.py',
    'export_converged_head.py', 'extract_foundation_features.py', 'foundation_common.py',
    'lesion_sampling.py', 'operating_policy.py', 'positive_tail_sampling.py', 'positive_tail_study.py',
    'run_clean_panderm_review.py', 'run_convergence_study.py', 'run_foundation_experiment.py',
    'run_siim_diversity_study.py', 'siim_diversity_evaluation.py', 'study_precision.py',
    'targeted_sampling.py', 'train_multitask.py', 'train_error_study.py',
    'training_callback_state.py', 'training_provenance.py', 'run_wsl_python.sh',
    'contrast_correction_study.py', 'test_contrast_correction_study.py',
    'train_contrast_correction.py', 'test_train_contrast_correction.py',
    'contrast_storage.py', 'test_contrast_storage.py',
    'fit_regime_audit.py', 'test_fit_regime_audit.py',
    'augmentation_preprocessing_audit.py', 'test_augmentation_preprocessing_audit.py',
    'test_controlled_sampling.py', 'test_siim_diversity_evaluation.py', 'test_evaluate_siim_diversity_gpu.py',
    'verify_contrast_correction_study.py', 'test_verify_contrast_correction_study.py',
    'verify_bcn_border_study.py', 'verify_controlled_error_study.py',
    'verify_positive_tail_study_postrun.py', 'verify_source_allocation_study.py',
    'evaluate_milk_selection_postdecision.py',
    'evaluate_contrast_selection_postdecision.py', 'test_evaluate_contrast_selection_postdecision.py',
    'write_fit_contrast_report.py', 'test_write_fit_contrast_report.py',
    'write_bcn_aux_weight_report.py', 'write_positive_tail_report.py', 'write_source_allocation_report.py',
    'check_contrast_software.py')))
read_json, now = legacy.read_json, legacy.now
immutable_json, verify_marker = legacy.immutable_json, legacy.verify_marker
check_frozen, child_run = legacy.check_frozen, legacy.child_run
relative, project_path = shared.relative, shared.project_path


def merge_input_bindings(destination, incoming):
    for name, expected in incoming.items():
        canonical = relative(project_path(name))
        if canonical in destination and destination[canonical] != expected:
            raise ValueError('Conflicting hashes for the same frozen input.')
        destination[canonical] = expected
    return destination


def add_bcn_gate(report):
    original = bool(report['pilot_success'])
    left = report['scoring']['control']['by_source']['BCN20000']['specificity']
    right = report['scoring']['candidate']['by_source']['BCN20000']['specificity']
    passed = bool(left is not None and right is not None and np.isfinite([left, right]).all() and right > left)
    report.update(original_primary_gates_passed=original,
        bcn_specificity_strictly_higher_vs_control=passed, pilot_success=original and passed)
    return report


def repeated_decision(reports):
    result = summarize_repeats(reports)
    original = bool(result['robust_development_success'])
    bcn = all(report['bcn_specificity_strictly_higher_vs_control'] is True for report in reports.values())
    result.update(original_robust_development_success=original, every_seed_bcn_specificity_strictly_higher=bcn,
        robust_development_success=original and bcn, accepted=original and bcn)
    return result


def validate_output(output):
    output = project_path(output)
    if output != OUTPUT.resolve():
        raise ValueError('Only the fixed contrast study metadata root is supported.')
    return output


def training_arguments(output, arm, seed):
    if seed not in SEEDS or arm not in ('control', *CANDIDATES):
        raise ValueError('Unplanned contrast seed or arm.')
    arguments = previous.training_arguments(output, 'control', seed)
    for flag, value in {
        '--output-root': str(ScopedStorage().training_directory(seed, arm) / 'training'),
        '--sampling-policy-file': str(output / 'policies' / f'{arm}_{seed}.json'),
    }.items():
        arguments[arguments.index(flag) + 1] = value
    if arm in CANDIDATES:
        arguments += ['--contrast-strength', str(CANDIDATES[arm])]
    return arguments


def verify_preflight_reference(output):
    """Recheck only the natural baseline; control closure is verified separately.

    The historical preflight remains bound as a record, not recursively replayed
    over unrelated OOF/failed-candidate checkpoints and predictions.
    """
    path = shared.PREFLIGHT
    original = read_json(path)
    completion = ORIGIN / 'study_complete.json'
    if (original.get('status') != 'passed' or original.get('issues') != []
            or original.get('original_study') != relative(ORIGIN)
            or original.get('original_study_complete_sha256') != file_hash(completion)):
        raise ValueError('Original preflight identity or completion changed.')
    required = [ROOT / '.keras/models/efficientnetv2-b1_notop.h5',
        legacy.NATURAL / 'best_finetune_model.keras',
        ORIGIN / 'baseline/baseline_verification.json', ORIGIN / 'baseline/natural_canonical_scores.csv']
    bindings = {relative(path): file_hash(path), relative(completion): file_hash(completion)}
    for item in required:
        expected = original.get('checked_sha256', {}).get(relative(item))
        if expected is None or file_hash(item) != expected:
            raise ValueError('Reused natural baseline/initializer changed after preflight.')
        bindings[relative(item)] = expected
    record = {'kind': 'scoped_external_completed_preflight', 'origin_path': relative(path),
        'origin_sha256': file_hash(path), 'new_full_verifier_run': False,
        'all_historical_bound_hashes_rechecked': False, 'checked_sha256': bindings,
        'interpretation': 'Rechecked natural checkpoint, canonical natural cache, baseline verification and ImageNet initializer. Original clean control closure is independently rechecked by external_control.json. Historical failed-candidate/OOF checkpoints are not reused or rehashed.'}
    immutable_json(output / 'preflight_reference.json', record)
    return record


def prepare_data(output):
    """Copy original identities and regenerate exactly the original V1 schedules."""
    output = validate_output(output)
    output.mkdir(parents=True, exist_ok=True)
    preflight = verify_preflight_reference(output)
    original = verify_marker(ORIGIN / 'data', 'data_complete.json')
    for name in DATA_FILES:
        previous.verified_copy(ORIGIN / 'data' / name, output / 'data' / name, original['outputs_sha256'][name])
    immutable_json(output / 'data/data_complete.json', {'status': 'complete',
        'origin_data_complete_sha256': file_hash(ORIGIN / 'data/data_complete.json'),
        'outputs_sha256': {name: file_hash(output / 'data' / name) for name in DATA_FILES},
        'preparation': 'Exact original partitions; no image, label or metadata changes.',
        'opened_protected_images': False})
    old_plan = read_json(ORIGIN / 'experiment_plan.json')
    for name in ('baseline_verification.json', 'natural_canonical_scores.csv'):
        source = ORIGIN / 'baseline' / name
        previous.verified_copy(source, output / 'baseline' / name, old_plan['input_sha256'][relative(source)])
    frame = pd.read_csv(output / 'data/base_training_manifest.csv', low_memory=False)
    fitting = frame.loc[frame.study_role.eq('fit')].copy()
    if not fitting.original_fold.isin([2, 3, 4]).all():
        raise ValueError('Sampling includes non-fitting rows.')
    weights = derive_base_source_weights(fitting)
    age = float(pd.to_numeric(fitting.age_approx, errors='coerce').median())
    age = age if np.isfinite(age) else 50.
    proofs = {}
    for seed in SEEDS:
        policy = make_policy(fitting, weights, seed=seed, head_epochs=2, fine_tune_epochs=4,
            steps_per_epoch=1000, batch_size=4, metadata_age_median=age)
        for arm in ('control', *CANDIDATES):
            immutable_json(output / 'policies' / f'{arm}_{seed}.json', policy)
        paths = [output / 'policies' / f'{arm}_{seed}.json' for arm in ('control', *CANDIDATES)]
        if len({file_hash(path) for path in paths}) != 1:
            raise ValueError('Candidate and control sampling policies differ.')
        _, draws = load_policy(paths[0], fitting)
        proofs[str(seed)] = {'all_draws_identical': True, 'policy_sha256': file_hash(paths[0]),
            'stage_draws': {key: len(value) for key, value in draws.items()}}
    immutable_json(output / 'prepared_sampling_proofs.json', proofs)
    runtime = shared.runtime_versions()
    external = shared.make_external_record(output, fitting, runtime)
    return preflight, external, runtime, proofs


def bound_evidence(output, name):
    """Require explicit, current C-project bindings from a root-produced record."""
    path = output / name
    record = read_json(path)
    bindings = {relative(path): file_hash(path)}
    values = record.get('inputs_sha256', record.get('checked_sha256', {}))
    if not values:
        raise ValueError('Evidence record lacks bound input files: ' + name)
    for item, expected in values.items():
        checked = project_path(item)
        if file_hash(checked) != expected:
            raise ValueError('Evidence input changed: ' + item)
        bindings[relative(checked)] = expected
    return record, bindings


def software_evidence(output):
    path = output / 'software_verification.json'
    evidence = read_json(path)
    checks = evidence.get('checks', [])
    if not checks or any(row.get('passed') is not True or not isinstance(row.get('tests'), int)
                         or row['tests'] < 1 for row in checks):
        raise ValueError('Passing pretraining software checks are required.')
    sources = evidence.get('pretraining_source_sha256', {})
    required = {'contrast_correction_study.py', 'test_contrast_correction_study.py',
        'train_contrast_correction.py', 'test_train_contrast_correction.py',
        'contrast_storage.py', 'test_contrast_storage.py', 'train_multitask.py',
        'evaluate_siim_diversity_gpu.py'}
    if not required <= set(sources):
        raise ValueError('Software evidence omits critical contrast sources.')
    bindings = {relative(path): file_hash(path)}
    for name, expected in {**sources, **evidence.get('reporting_source_sha256', {})}.items():
        source = project_path(name)
        if file_hash(source) != expected:
            raise ValueError('Software source changed after checks.')
        bindings[relative(source)] = expected
    logs = evidence.get('logs_sha256', {})
    attempts = evidence.get('attempt_records_sha256', {})
    if not logs or not attempts or any(row.get('log') not in logs for row in checks):
        raise ValueError('Software check logs and preserved attempts are required.')
    successful = f"software_attempts/attempt_{evidence.get('attempt')}.json"
    if successful not in attempts:
        raise ValueError('Successful software attempt is unbound.')
    for name, expected in {**logs, **attempts}.items():
        item = project_path(output / name, output)
        if file_hash(item) != expected:
            raise ValueError('Software evidence log/attempt changed.')
        bindings[relative(item)] = expected
        if name in attempts:
            attempt = read_json(item)
            if name == successful and attempt != {k: v for k, v in evidence.items() if k != 'attempt_records_sha256'}:
                raise ValueError('Software attempt disagrees with final evidence.')
            for log, expected_log in attempt.get('logs_sha256', {}).items():
                checked = project_path(output / log, output)
                if file_hash(checked) != expected_log:
                    raise ValueError('Preserved attempt log changed.')
                bindings[relative(checked)] = expected_log
    return bindings


def prepare(output):
    output = validate_output(output)
    preflight, external, runtime, proofs = prepare_data(output)
    bindings = software_evidence(output)
    evidence, audit_bindings = bound_evidence(output, 'audit/hypothesis.json')
    if (evidence.get('fitting_diagnostic_complete') is not True or evidence.get('protected_outcomes_used') is not False
            or not isinstance(evidence.get('hypothesis'), str) or not evidence['hypothesis'].strip()):
        raise ValueError('Completed fit/augmentation evidence and a concrete hypothesis are required.')
    independent, independent_bindings = bound_evidence(output, 'preparation_verification.json')
    if independent.get('status') != 'passed' or independent.get('issues') != []:
        raise ValueError('Independent preparation verification must pass before freeze.')
    for values in (audit_bindings, independent_bindings, preflight['checked_sha256'], external['files_sha256']):
        merge_input_bindings(bindings, values)
    paths = [output / name for name in ('data/data_complete.json', 'prepared_sampling_proofs.json',
        'preflight_reference.json', 'seed_42/control/external_control.json',
        'baseline/baseline_verification.json', 'baseline/natural_canonical_scores.csv')]
    paths += [output / 'data' / name for name in DATA_FILES] + sorted((output / 'policies').glob('*.json'))
    paths += [ROOT / '.keras/models/efficientnetv2-b1_notop.h5']
    historical = {}
    for name in ('siim_diversity_20261104', 'training_error_study_20261104', 'source_allocation_20261106',
                 'source_independence_20261106', 'budget_extension_20261106', 'positive_tail_20261106',
                 'bcn_border_20261106', 'bcn_aux_weight_20261106', 'milk_diversity_20261107'):
        directory = ROOT / 'artifacts' / name
        # Historical failures inform the inventory only. Do not traverse their
        # unrelated checkpoints; the actually reused control is verified above.
        completion = read_json(directory / 'study_complete.json')
        if completion.get('outputs_sha256', {}).get('study_result.json') != file_hash(directory / 'study_result.json'):
            raise ValueError('Historical result lacks its original completion binding.')
        result = read_json(directory / 'study_result.json')
        if result['decision'].get('accepted') is not False:
            raise ValueError('Prior completed-study premise changed.')
        historical[name] = {'accepted': False, 'reason': result['decision'].get('reason'),
            'study_result_sha256': file_hash(directory / 'study_result.json')}
        paths += [directory / 'study_complete.json', directory / 'study_result.json']
    merge_input_bindings(bindings, {relative(path): file_hash(path) for path in paths})
    path = output / 'experiment_plan.json'
    plan = {'version': 1, 'preregistered_at': read_json(path)['preregistered_at'] if path.exists() else now(),
        'hypothesis': evidence['hypothesis'], 'audit_evidence': relative(output / 'audit/hypothesis.json'),
        'single_changed_factor': 'Training-only RandomContrast factor/value_range correction; two fixed strengths. All data, source/class/group draws, architecture, losses, metadata, initialization and optimizer budget unchanged.',
        'contrast_candidates': CANDIDATES, 'contrast_recipes': {arm: adapter.recipe(value) for arm, value in CANDIDATES.items()},
        'candidate_selection': 'Train both seed42 candidates; select highest inner specificity@95%, ties prefer0.18. Winner frozen before any new calibration/scoring. Runner-up is never scored or substituted after failure.',
        'selection': 'Best direct-head inner specificity@95% across completed head/fine stages; earliest stage/epoch ties.',
        'inner_gate': 'Winner strictly exceeds the matched control inner specificity before new outer inference.',
        'calibration': 'Calibration labels alone set97.5% empirical sensitivity threshold; freeze before scored inference. Preserve historical cached control threshold.',
        'success': 'Against BOTH matched control and natural: >=20% fewerFP, >=95%sensitivity, no extra totalFN, higher accuracy and balancedaccuracy. Every source sensitivity loss<=3pp and extraFN<=1; specificity loss<=3pp. BCN specificity must strictly improve versus control.',
        'repeat_rule': 'Only fully passing seed42 winner authorizes exactly137/314 with the same strength and fresh matched controls. Complete both repeat pairs; inner failures receive no outer inference. Original robust gates plus BCN gain every seed.',
        'stopping': 'At most two pilot candidates plus four conditional repeat runs. No new strength, runner-up, seed, threshold, architecture, budget or loss fallback. A negative result completes this study.',
        'pilot_seed': 42, 'conditional_repeat_seeds': [137, 314], 'maximum_new_training_runs': 6,
        'budget_per_run': {'head_epochs': 2, 'fine_epochs': 4, 'microbatches_per_epoch': 1000,
            'batch_size': 4, 'accumulation': 4, 'image_draws': 24000, 'nominal_optimizer_updates': 1500},
        'initialization': 'Fresh ImageNet only. Original seed42 control is reused; every candidate initial full variable/RNG fingerprint and unknown-metadata schema must match its control. The adapter must verify the control fingerprint before mutation or training updates. Never initialize from a project checkpoint.',
        'expected_initializer_argument': 'At dispatch append exactly one --expected-initialization-sha256 from the hash-verified matched control model_initialization.json. This integrity-derived value is not a tuned hyperparameter; persist its source binding in each candidate initialization_expectation.json.',
        'inference': {'batch_size': 4, 'image_size': 300, 'views': 1, 'tta_scheme': 'd4_v2',
            'metadata_policy': 'unknown', 'aggregation': 'sigmoid_mean_clipped_logit', 'changed': False},
        'partitions': 'Exact original fit/inner-selection/calibration/scoring identities. No protected test/HIBA/external inference. No split search.',
        'uncertainty': 'Unchanged2000 paired group-bootstrap replicates, seed20261104, separate calibration/scoring resampling and thresholdrefit. Conditional on fitted models; two-strength inner selection and historical adaptive reuse limit interpretation.',
        'compute_estimate': 'Local GTX1650 only: two pilot runs approximately60–120minutes plus inference; up to4repeat runs. At most6newruns; no paid services.',
        'process_timeout_seconds': 10800, 'minimum_free_bytes_before_each_new_run': 1000000000,
        'storage': {'metadata_root': relative(output), 'training_root': TRAINING_ROOT_WINDOWS,
            'delete_historical_or_current_artifacts': False, 'training_record_format': 'scoped_external_training'},
        'source_weights': weights_from_policy(output), 'schedule_proofs': proofs,
        'prior_completed_experiments': historical, 'input_sha256': bindings,
        'code_sha256': {name: file_hash(ROOT / name) for name in CODE}, 'runtime': runtime,
        'control_reuse': {'seed': 42, 'reference_record': relative(output / 'seed_42/control/external_control.json'),
            'reference_sha256': file_hash(output / 'seed_42/control/external_control.json'),
            'new_training': False, 'new_inference': False, 'outcome_based_control_selection': False,
            'scored_cache_predates_current_threshold_freeze': True},
        'limitations': ['Development evidence only; reused validation and adaptive history are not independent confirmation.',
            'Repairing an augmentation defect does not guarantee model gains or identify the sole cause of BCN errors.',
            'Known patients/lesions grouped; missing identifiers prevent complete patient-independence certification.',
            'Two fixed candidates receive inner selection; report both and never select using outer outcomes.',
            'Cached control is noncontemporaneous; natural reference has a different longer training budget.',
            'No publication, release replacement, clinical-use claim or automatic promotion.'],
        'test_inference': False, 'independent_confirmation_eligible': False, 'automatic_promotion': False,
        'arguments': {str(seed): {arm: training_arguments(output, arm, seed) for arm in ('control', *CANDIDATES)} for seed in SEEDS}}
    immutable_json(path, plan)
    for name in CODE:
        previous.verified_copy(ROOT / name, output / 'code_snapshot' / name, plan['code_sha256'][name])
    return plan


def weights_from_policy(output):
    return read_json(output / 'policies/control_42.json')['source_probabilities_given_class']


def verify_plan_dispatch(output, plan):
    record, _ = bound_evidence(output, 'frozen_plan_verification.json')
    if (record.get('status') != 'passed' or record.get('issues') != []
            or record.get('checked_sha256', {}).get(relative(output / 'experiment_plan.json'))
            != file_hash(output / 'experiment_plan.json')):
        raise ValueError('Independent frozen-plan verification is required before training.')
    if read_json(output / 'experiment_plan.json') != plan:
        raise ValueError('Dispatch plan differs from the independently verified plan.')


def verify_treatment(run, arm, plan):
    config = read_json(run / 'run_config.json')
    for key, expected in adapter.FIXED_RECIPE.items():
        if config.get(key) != expected:
            raise ValueError('Training configuration differs from the fixed matched recipe: ' + key)
    if arm == 'control':
        if any(key in config for key in adapter.TREATMENT_KEYS):
            raise ValueError('Control unexpectedly carries a contrast treatment.')
        return
    if arm not in CANDIDATES:
        raise ValueError('Unknown contrast treatment.')
    initial = read_json(run / 'model_initialization.json')
    expected = adapter.treatment_config(CANDIDATES[arm], initial['sha256'])
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('Training run has the wrong or unbound contrast treatment.')
    proof = read_json(run / 'contrast_treatment_audit.json')
    if (proof.get('recipe') != plan['contrast_recipes'][arm]
            or proof.get('all_variable_bytes_and_rng_preserved') is not True
            or proof.get('only_declared_model_config_fields_changed') is not True
            or proof.get('expected_initialization_sha256') != initial['sha256']
            or proof.get('initial_fingerprint_before') != proof.get('initial_fingerprint_after')
            or proof.get('initial_fingerprint_after') != initial['sha256']):
        raise ValueError('Contrast correction lacks a matching initialization/configuration proof.')


def training_record(output, seed, arm, plan):
    scope = ScopedStorage()
    path = output / f'seed_{seed}' / arm / 'external_training_record.json'
    record = read_json(path)
    scope.verify_training_record(record)
    if record['seed'] != seed or record['arm'] != arm:
        raise ValueError('Training record belongs to another seed/arm.')
    run = scope.resolve(record['run_directory'], must_exist=True)
    verify_treatment(run, arm, plan)
    if arm in CANDIDATES:
        expectation = read_json(path.parent / 'initialization_expectation.json')
        source = scope.verify_binding(expectation['control_initialization'])
        if seed == 42:
            old = read_json(output / 'seed_42/control/external_control.json')
            expected_source = project_path(old['run_dir'], ORIGIN) / 'model_initialization.json'
        else:
            old = read_json(output / f'seed_{seed}/control/external_training_record.json')
            expected_source = scope.resolve(old['run_directory']) / 'model_initialization.json'
        initial = read_json(run / 'model_initialization.json')['sha256']
        if (source != expected_source.resolve() or expectation.get('seed') != seed or expectation.get('arm') != arm
                or expectation.get('plan_fingerprint') != fingerprint(plan)
                or expectation.get('checked_before_candidate_training') is not True
                or expectation.get('expected_initialization_sha256') != initial
                or read_json(source)['sha256'] != initial):
            raise ValueError('Candidate expected initializer is not bound to the matched control.')
    selection = read_json(path.parent / 'selection.json')
    actual = shared.select_checkpoint(run, 4)
    def normalized(value):
        value = {**value, 'selected': dict(value['selected']), 'candidates': [dict(x) for x in value['candidates']]}
        for item in [value['selected'], *value['candidates']]:
            item['checkpoint'] = scope.locator(scope.resolve(item['checkpoint']))
        return value
    if normalized(selection) != normalized(actual):
        raise ValueError('C selection does not match the completed D training histories/checkpoints.')
    if read_json(scope.training_directory(seed, arm) / 'selection.json') != selection:
        raise ValueError('D and C selections disagree.')
    return run


def expected_initialization(output, plan, seed, arm):
    if arm not in CANDIDATES:
        raise ValueError('Only repaired candidates require an expected initializer.')
    if seed == 42:
        record = shared.external_control(output, plan)
        control = project_path(record['run_dir'], ORIGIN)
    else:
        control = training_record(output, seed, 'control', plan)
    source = control / 'model_initialization.json'
    value = {'seed': seed, 'arm': arm, 'plan_fingerprint': fingerprint(plan),
        'expected_initialization_sha256': read_json(source)['sha256'],
        'control_initialization': ScopedStorage().binding(source),
        'checked_before_candidate_training': True}
    immutable_json(output / f'seed_{seed}' / arm / 'initialization_expectation.json', value)
    return value['expected_initialization_sha256']


def train_arm(output, plan, seed, arm):
    if seed not in SEEDS or arm not in ('control', *CANDIDATES) or (seed == 42 and arm == 'control'):
        raise ValueError('Unplanned new training run.')
    check_frozen(plan)
    if seed != 42:
        winner = verify_winner(output)
        pilot = read_json(output / 'seed_42/report.json')
        if (pilot.get('pilot_success') is not True or pilot.get('plan_fingerprint') != fingerprint(plan)
                or arm not in ('control', winner['winner_arm'])):
            raise ValueError('Repeats require a passing pilot and its fixed winning treatment.')
    scope = ScopedStorage(); directory = scope.training_directory(seed, arm)
    meta = output / f'seed_{seed}' / arm
    record_path = meta / 'external_training_record.json'
    if record_path.exists():
        return training_record(output, seed, arm, plan)
    marker = directory / 'training_complete.json'
    if not marker.exists():
        runs = sorted((directory / 'training').glob('run_*'))
        if len(runs) > 1:
            raise ValueError('Ambiguous resumable training run.')
        root = scope.roots['training']
        existing = root
        while not existing.exists():
            existing = existing.parent
        if shutil.disk_usage(existing).free < plan['minimum_free_bytes_before_each_new_run']:
            raise ValueError('Insufficient D training free space; no artifacts deleted.')
        script = 'train_multitask.py' if arm == 'control' else 'train_contrast_correction.py'
        command = [sys.executable, str(ROOT / script), *plan['arguments'][str(seed)][arm]]
        if arm in CANDIDATES:
            command += ['--expected-initialization-sha256', expected_initialization(output, plan, seed, arm)]
        if runs:
            command += ['--resume-run-dir', str(runs[0])]
        duration = child_run(output, f'seed{seed}_{arm}_training', command, meta / 'training.log', plan)
        runs = sorted((directory / 'training').glob('run_*'))
        if len(runs) != 1:
            raise ValueError('Expected exactly one completed training run.')
        run = runs[0]; verify_treatment(run, arm, plan)
        selection = shared.select_checkpoint(run, 4)
        immutable_json(directory / 'selection.json', selection)
        artifacts = [p for p in run.rglob('*') if p.is_file() and p.suffix in {'.json', '.csv', '.keras', '.h5'}]
        artifacts += [directory / 'selection.json']
        immutable_json(marker, {'status': 'complete', 'completed_at': now(), 'run_dir': str(run),
            'last_attempt_runtime_seconds': duration,
            'outputs_sha256': {p.relative_to(directory).as_posix(): file_hash(p) for p in artifacts}})
    record = scope.bind_training_marker(marker)
    previous.verified_copy(directory / 'selection.json', meta / 'selection.json', file_hash(directory / 'selection.json'))
    immutable_json(record_path, record)
    return training_record(output, seed, arm, plan)


def select_winner(pair):
    rows = []
    for arm, strength in CANDIDATES.items():
        path = pair / arm / 'selection.json'
        value = read_json(path)
        if value.get('calibration_or_scoring_used') is not False or not np.isfinite(value['selected']['score']):
            raise ValueError('Winner requires finite inner-only selection scores.')
        rows.append({'arm': arm, 'contrast_strength': strength, 'selection_sha256': file_hash(path),
            'selected': value['selected']})
    winner = max(rows, key=lambda row: (row['selected']['score'], row['contrast_strength']))
    value = {'winner_arm': winner['arm'], 'contrast_strength': winner['contrast_strength'],
        'rule': 'Maximum inner specificity@95%; exact ties prefer0.18. No outer outcomes.',
        'candidates': rows, 'calibration_or_scoring_used': False,
        'selected_at': read_json(pair / 'winner.json')['selected_at'] if (pair / 'winner.json').exists() else now()}
    immutable_json(pair / 'winner.json', value)
    return value


def verify_winner(output):
    winner = read_json(output / 'seed_42/winner.json')
    if select_winner(output / 'seed_42') != winner:
        raise ValueError('Pilot winner changed.')
    return winner


def alias_candidate(pair, winner):
    arm = winner['winner_arm']
    source = pair / arm / 'selection.json'
    previous.verified_copy(source, pair / 'candidate/selection.json', file_hash(source))
    immutable_json(pair / 'candidate/selected_treatment.json', {'arm': arm,
        'contrast_strength': winner['contrast_strength'], 'selection_sha256': file_hash(source),
        'pilot_winner_fingerprint': fingerprint(winner), 'calibration_or_scoring_used': False})


def ensure_no_loser_inference(pair, winner):
    for arm in CANDIDATES:
        if any((pair / arm / role).exists() for role in ('calibration', 'scoring')):
            raise ValueError('All outer inference must use the winner-only candidate alias.')
    if read_json(pair / 'candidate/selected_treatment.json')['arm'] != winner['winner_arm']:
        raise ValueError('Candidate alias is not the frozen pilot winner.')


def verify_pair_training(output, plan, seed):
    pair = output / f'seed_{seed}'
    winner = verify_winner(output)
    arms = tuple(CANDIDATES) if seed == 42 else ('control', winner['winner_arm'])
    for arm in arms:
        training_record(output, seed, arm, plan)
    ensure_no_loser_inference(pair, winner)
    return winner


def run_pair(output, plan, seed):
    check_frozen(plan)
    pair = output / f'seed_{seed}'
    record = shared.external_control(output, plan) if seed == 42 else None
    if seed != 42:
        pilot = read_json(output / 'seed_42/report.json')
        if pilot.get('pilot_success') is not True or pilot.get('plan_fingerprint') != fingerprint(plan):
            raise ValueError('Conditional repeats require the fully passing frozen pilot.')
    if (pair / 'pair_complete.json').exists():
        verify_marker(pair, 'pair_complete.json'); winner = verify_pair_training(output, plan, seed)
        report = read_json(pair / 'report.json')
        expected_arms = list(CANDIDATES) if seed == 42 else [winner['winner_arm']]
        if (report.get('seed') != seed or report.get('plan_fingerprint') != fingerprint(plan)
                or report.get('winner_arm') != winner['winner_arm']
                or report.get('contrast_strength') != winner['contrast_strength']
                or report.get('attempted_candidate_arms') != expected_arms):
            raise ValueError('Completed pair belongs to another seed or plan.')
        return report
    control = project_path(record['run_dir'], ORIGIN) if record else train_arm(output, plan, seed, 'control')
    candidates = tuple(CANDIDATES) if seed == 42 else (verify_winner(output)['winner_arm'],)
    runs = {arm: train_arm(output, plan, seed, arm) for arm in candidates}
    initial = read_json(control / 'model_initialization.json'); schema = read_json(control / 'metadata_schema.json')
    for run in runs.values():
        if read_json(run / 'model_initialization.json') != initial or read_json(run / 'metadata_schema.json') != schema:
            raise ValueError('Matched initial variable/RNG fingerprint or metadata schema differs.')
    immutable_json(pair / 'matched_initialization.json', {'identical': True, 'initialization': initial,
        'matched_arms': list(candidates), 'metadata_schema_sha256': file_hash(control / 'metadata_schema.json'),
        'control_is_external': record is not None})
    winner = select_winner(pair) if seed == 42 else verify_winner(output)
    alias_candidate(pair, winner); ensure_no_loser_inference(pair, winner)
    gate = shared.inner_selection_gate(pair, record)
    actual_runs = {'control': control, 'candidate': runs[winner['winner_arm']]}
    fresh = ('candidate',) if record else ('control', 'candidate')
    training_arms = list(candidates) if record else ['control', *candidates]
    names = ['report.json', 'matched_initialization.json', 'inner_selection_gate.json',
        'candidate/selection.json', 'candidate/selected_treatment.json']
    for arm in training_arms:
        names += [f'{arm}/{name}' for name in ('selection.json', 'external_training_record.json',
            'training.log', 'training.attempts.json')]
        if arm in CANDIDATES:
            names += [f'{arm}/initialization_expectation.json']
    if seed == 42:
        names += ['winner.json', 'control/external_control.json']
    if not gate['passed']:
        if any((pair / arm / role).exists() for arm in fresh for role in ('calibration', 'scoring')):
            raise ValueError('Inner-rejected pair has outer inference artifacts.')
        report = {'seed': seed, 'plan_fingerprint': fingerprint(plan), 'pilot_success': False,
            'inner_selection_gate_passed': False, 'outer_evaluation_skipped': True,
            'original_primary_gates_passed': False, 'bcn_specificity_strictly_higher_vs_control': None,
            'reason': 'Frozen winner did not strictly improve matched-control inner specificity@95%.',
            'selection_gate': gate, 'comparisons': {}}
    else:
        for role in ('calibration', 'scoring'):
            manifest = output / 'data' / ('calibration_manifest.csv' if role == 'calibration' else 'scored_manifest.csv')
            for arm in fresh:
                run = actual_runs[arm]; destination = pair / arm / role
                selected = read_json(pair / arm / 'selection.json')['selected']
                if role == 'scoring':
                    previous.bind_scoring_policy(pair, arm)
                if not (destination / 'inference_complete.json').exists():
                    command = [sys.executable, str(ROOT / 'evaluate_siim_diversity_gpu.py'), '--model', selected['checkpoint'],
                        '--expected-model-sha256', selected['sha256'], '--run-dir', str(run), '--manifest', str(manifest),
                        '--output', str(destination), '--seed', str(seed)]
                    child_run(output, f'seed{seed}_{arm}_{role}', command, pair / arm / f'{role}.log', plan)
                verify_treatment(run, 'control' if arm == 'control' else winner['winner_arm'], plan)
                legacy.verify_inference(destination, run, manifest, selected)
            if role == 'calibration':
                calibration = shared.combine_scores(output, seed, role, record)
                thresholds = {arm: fit_recall_threshold(calibration.target, calibration[arm], .975) for arm in ARMS}
                shared.freeze_policy(pair, manifest, thresholds, record)
        if record:
            shared.verify_external_record(record)
        scoring = shared.combine_scores(output, seed, 'scoring', record)
        report, decisions = previous.evaluate_candidate(calibration, scoring)
        if report['thresholds'] != read_json(pair / 'frozen_operating_policy.json')['thresholds']:
            raise ValueError('Scoring changed the frozen threshold.')
        add_bcn_gate(report)
        report.update(seed=seed, plan_fingerprint=fingerprint(plan), inner_selection_gate_passed=True,
            outer_evaluation_skipped=False, selection_gate=gate)
        save_csv(calibration, pair / 'calibration_scores.csv'); save_csv(scoring, pair / 'scoring_scores.csv')
        save_csv(decisions, pair / 'scored_decisions.csv')
        names += ['calibration_scores.csv', 'scoring_scores.csv', 'scored_decisions.csv', 'frozen_operating_policy.json']
        names += [f'{arm}/{name}' for arm in fresh for name in ('calibration/inference_complete.json',
            'scoring/inference_complete.json', 'calibration.attempts.json', 'scoring.attempts.json',
            'calibration.log', 'scoring.log', 'scoring_policy_binding.json')]
    report.update(winner_arm=winner['winner_arm'], contrast_strength=winner['contrast_strength'],
        attempted_candidate_arms=list(candidates), hypothesis=plan['hypothesis'],
        control_reuse={'external': record is not None, 'new_training': record is None,
            'new_inference': record is None and gate['passed'],
            'scored_cache_predates_current_threshold_freeze': record is not None})
    save_json(pair / 'report.json', report)
    verify_pair_training(output, plan, seed)
    save_json(pair / 'pair_complete.json', {'completed_at': now(), 'seed': seed,
        'inner_selection_gate_passed': gate['passed'], 'outer_evaluation_skipped': not gate['passed'],
        'outputs_sha256': {name: file_hash(pair / name) for name in dict.fromkeys(names)},
        'external_training_records_require_scoped_verification': True})
    return report


def finish(output, plan, reports, elapsed):
    if reports[42]['pilot_success']:
        if set(reports) != set(SEEDS):
            raise ValueError('A passing pilot must complete both fixed matched repeat pairs.')
        if any(report['outer_evaluation_skipped'] for report in reports.values()):
            decision = {'accepted': False, 'robust_development_success': False,
                'reason': 'A fixed-strength repeat failed inner selection; both repeat training pairs completed.'}
        else:
            decision = repeated_decision(reports)
    else:
        if set(reports) != {42}:
            raise ValueError('Failed pilot cannot authorize repeat training.')
        decision = {'accepted': False, 'reason': 'Frozen pilot winner failed an inner or outer gate; no runner-up substitution or repeats.',
            'comparisons': reports[42]['comparisons']}
    winner = verify_winner(output)
    save_json(output / 'study_result.json', {'decision': decision, 'completed_seeds': list(reports),
        'unattempted_seeds': [seed for seed in SEEDS if seed not in reports], 'external_control_seed': 42,
        'unscored_seeds': [seed for seed, report in reports.items() if report['outer_evaluation_skipped']],
        'candidate_strengths_attempted': list(CANDIDATES.values()), 'winner_arm': winner['winner_arm'],
        'contrast_strength': winner['contrast_strength'], 'runner_up_scored': False,
        'independent_confirmation': False, 'automatic_promotion': False, 'last_driver_runtime_seconds': elapsed})
    check_frozen(plan)
    names = ['experiment_plan.json', 'study_result.json', 'preflight_reference.json', 'data/data_complete.json',
        'preparation_verification.json', 'prepared_sampling_proofs.json', 'seed_42/control/external_control.json']
    names += [f'seed_{seed}/pair_complete.json' for seed in reports] + [f'code_snapshot/{name}' for name in CODE]
    for seed in reports:
        verify_pair_training(output, plan, seed)
    save_json(output / 'study_complete.json', {'status': 'complete', 'completed_at': now(),
        'outputs_sha256': {name: file_hash(output / name) for name in names},
        'external_training_records_require_scoped_verification': True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--data-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(); output = validate_output(args.output)
    if args.data_only:
        prepare_data(output); return
    if args.prepare_only:
        prepare(output); return
    import fcntl
    from run_foundation_experiment import assert_idle
    with (ROOT / 'artifacts/recovery_pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); assert_idle()
        start = time.monotonic()
        try:
            plan = prepare(output); check_frozen(plan)
            if (output / 'study_complete.json').exists():
                verify_marker(output, 'study_complete.json')
                for seed in read_json(output / 'study_result.json')['completed_seeds']:
                    verify_pair_training(output, plan, seed)
                return
            verify_plan_dispatch(output, plan)
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]['pilot_success']:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
            finish(output, plan, reports, time.monotonic() - start)
            save_json(output / 'status.json', {'status': 'complete', 'updated_at': now(), 'completed_seeds': list(reports)})
        except BaseException as error:
            save_json(output / 'status.json', {'status': 'failed', 'updated_at': now(), 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
