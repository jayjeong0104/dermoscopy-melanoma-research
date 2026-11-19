"""One fixed, diagnosis-matched MILK diversity pilot with unchanged strict gates."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import pandas as pd
from artifact_io import save_csv
from compare_model_runs import file_hash
from controlled_sampling import make_policy, derive_base_source_weights, canonical_frame, digest
from development_evaluation import fit_recall_threshold
from foundation_common import ROOT, fingerprint, save_json
import positive_tail_study as shared
import controlled_error_study as previous
import run_siim_diversity_study as legacy
import bcn_aux_weight_study as reference
import milk_diversity_sampling as sampling

OUTPUT = ROOT / 'artifacts/milk_diversity_20261107'
ORIGIN = shared.ORIGIN
ARMS = shared.ARMS
SEEDS = (42, 137, 314)
DATA_FILES = shared.DATA_FILES
ALL_DATA_FILES = (*DATA_FILES, 'augmented_training_manifest.csv', 'augmented_study_folds.csv')
CODE = tuple(dict.fromkeys((*reference.CODE,
    'milk_diversity_study.py', 'test_milk_diversity_study.py',
    'milk_diversity_sampling.py', 'test_milk_diversity_sampling.py', 'train_milk_diversity.py',
    'launch_milk_diversity_study.sh', 'prepare_milk_quality.py', 'test_prepare_milk_quality.py',
    'verify_milk_diversity_study.py', 'test_verify_milk_diversity_study.py',
    'check_milk_diversity_software.py', 'write_milk_diversity_report.py', 'test_write_milk_diversity_report.py',
    'evaluate_milk_selection_postdecision.py', 'test_evaluate_milk_selection_postdecision.py')))
read_json, now = legacy.read_json, legacy.now
immutable_json, verify_marker = legacy.immutable_json, legacy.verify_marker
check_frozen, child_run = legacy.check_frozen, legacy.child_run
relative, project_path = shared.relative, shared.project_path
add_bcn_gate, repeated_decision = reference.add_bcn_gate, reference.repeated_decision


def training_arguments(output, arm, seed):
    arguments = previous.training_arguments(output, arm, seed)
    if arm == 'candidate':
        for flag, filename in [('--manifest', 'augmented_training_manifest.csv'),
                               ('--fold-assignments', 'augmented_study_folds.csv')]:
            arguments[arguments.index(flag) + 1] = str(output / 'data' / filename)
    return arguments


def immutable_csv(path, frame):
    payload = frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError('Prepared data changed: ' + str(path))
    else:
        with path.open('xb') as handle:
            handle.write(payload)


def merge_input_bindings(destination, incoming):
    """Normalize Windows/WSL aliases before merging; never hide hash conflicts."""
    for name, expected in incoming.items():
        canonical = relative(project_path(name))
        if canonical in destination and destination[canonical] != expected:
            raise ValueError('Conflicting hashes for the same study input: ' + canonical)
        destination[canonical] = expected
    return destination


def pretraining_amendment(output):
    directory = output / 'pretraining_attempts/attempt_1'
    if not directory.exists():
        return None, {}
    record_path, old_plan = directory / 'amendment.json', directory / 'experiment_plan.json'
    record = read_json(record_path)
    if (record.get('new_training_runs') != 0 or record.get('model_outputs_observed') is not False
            or record.get('scientific_protocol_changed') is not False
            or record.get('original_plan_sha256') != file_hash(old_plan)):
        raise ValueError('Pretraining portability amendment evidence is inconsistent.')
    bindings = merge_input_bindings({}, {relative(path): file_hash(path) for path in (record_path, old_plan)})
    return {'reason': record['reason'], 'original_plan_sha256': record['original_plan_sha256'],
            'record_path': relative(record_path), 'new_training_before_amendment': 0,
            'model_outputs_observed_before_amendment': False, 'scientific_protocol_changed': False,
            'scope': 'Canonical project-relative POSIX input-binding paths and collision guards only; data, sampling schedules, candidate fraction, architecture, losses, budgets, selection, calibration, scoring gates and conditional seeds unchanged.'}, bindings


def quality_evidence(output):
    directory = output / 'quality'
    marker_path = directory / 'quality_complete.json'
    marker = read_json(marker_path)
    if (marker.get('status') != 'complete' or marker.get('protected_outcomes_used') is not False
            or marker.get('patient_independence_certified') is not False):
        raise ValueError('Completed, limited-scope MILK quality review required.')
    bindings = {relative(marker_path): file_hash(marker_path)}
    for key in ('inputs_sha256', 'outputs_sha256', 'code_sha256'):
        if not marker.get(key):
            raise ValueError('Quality completion lacks source/output bindings.')
        for name, expected in marker[key].items():
            path = project_path(name)
            if file_hash(path) != expected:
                raise ValueError('Quality evidence changed: ' + name)
            bindings[relative(path)] = expected
    manifest = directory / 'eligible_training_manifest.csv'
    if relative(manifest) not in bindings:
        raise ValueError('Quality manifest is not completion-bound.')
    frame = pd.read_csv(manifest, low_memory=False)
    required = {'study_role', 'split', 'source', 'target', 'diagnosis', 'diagnosis_label_available',
                'image_path', 'sha256', 'lesion_id', 'split_group_id', 'patient_id',
                'original_image_manipulation', 'original_diagnosis_full', 'diagnosis_method',
                'original_binary_label', 'original_auxiliary_mask', 'patient_identity_missing'}
    if not required <= set(frame) or frame.empty:
        raise ValueError('MILK eligibility manifest incomplete.')
    if (not frame.source.eq(sampling.SOURCE).all() or not frame.study_role.eq('fit').all()
            or not frame.split.eq('train').all() or not frame.diagnosis_label_available.eq(1).all()
            or set(frame.diagnosis) != sampling.original.DIAGNOSES
            or not frame.target.eq(frame.diagnosis.eq('MEL').astype(int)).all()
            or not frame.original_image_manipulation.eq('instrument only').all()
            or frame.original_diagnosis_full.fillna('').str.contains('metast', case=False).any()
            or not frame.diagnosis_method.eq('histopathology').all()
            or not pd.to_numeric(frame.original_binary_label).eq(frame.target).all()
            or not pd.to_numeric(frame.original_auxiliary_mask).eq(1).all()
            or not pd.to_numeric(frame.patient_identity_missing).eq(1).all()):
        raise ValueError('MILK eligibility changed roles, supported diagnoses or binary labels.')
    canonical = canonical_frame(frame)
    if canonical.patient_id.notna().any() or canonical.lesion_id.duplicated().any():
        raise ValueError('MILK patient identities invented or one-image/lesion contract changed.')
    for row in frame.itertuples(index=False):
        path = project_path(row.image_path)
        if file_hash(path) != row.sha256 or marker['extracted_image_sha256'].get(row.image_id) != row.sha256:
            raise ValueError('Eligible MILK image differs from reviewed bytes.')
        bindings[relative(path)] = row.sha256
    return frame, bindings


def validate_augmentation(base, milk, augmented, folds, augmented_folds):
    if not set(milk.source) == {sampling.SOURCE} or sampling.SOURCE in set(base.source):
        raise ValueError('Added source is not isolated from original data.')
    if not milk.study_role.eq('fit').all() or not milk.split.eq('train').all():
        raise ValueError('Added MILK data may only enter fitting.')
    keys = ['source', 'image_id']
    if augmented.duplicated(keys).any() or len(augmented) != len(base) + len(milk):
        raise ValueError('Duplicate or missing augmented image identity.')
    if set(milk.split_group_id) & set(base.split_group_id) or set(milk.lesion_id) & set(base.lesion_id):
        raise ValueError('Added data collide with an original recorded group.')
    if set(milk.sha256) & set(base.sha256):
        raise ValueError('Added raw bytes overlap original data.')
    old = augmented.loc[augmented.source.ne(sampling.SOURCE), base.columns].reset_index(drop=True)
    if not old.fillna('').astype(str).equals(base.reset_index(drop=True).fillna('').astype(str)):
        raise ValueError('Original manifest columns/rows changed.')
    old_folds = augmented_folds.loc[~augmented_folds.split_group_id.isin(milk.split_group_id)].reset_index(drop=True)
    if not old_folds.fillna('').astype(str).equals(folds.reset_index(drop=True).fillna('').astype(str)):
        raise ValueError('Original split assignments changed.')
    if augmented_folds.split_group_id.duplicated().any() or not pd.to_numeric(
            augmented_folds.loc[augmented_folds.split_group_id.isin(milk.split_group_id), 'fold']).eq(2).all():
        raise ValueError('MILK fold assignment must be fitting fold2 only.')


def prepare_data(output):
    output.mkdir(parents=True, exist_ok=True)
    preflight = shared.verify_preflight_reference(output)
    milk, quality_inputs = quality_evidence(output)
    old_data = verify_marker(ORIGIN / 'data', 'data_complete.json')
    for name in DATA_FILES:
        previous.verified_copy(ORIGIN / 'data' / name, output / 'data' / name, old_data['outputs_sha256'][name])
    base = pd.read_csv(output / 'data/base_training_manifest.csv', low_memory=False)
    fitting = base.loc[base.study_role.eq('fit')].copy()
    if not fitting.original_fold.isin([2, 3, 4]).all():
        raise ValueError('Original fitting scope differs.')
    milk = milk.copy()
    milk['original_fold'] = 2
    augmented = pd.concat([base, milk], ignore_index=True, sort=False)
    folds = pd.read_csv(output / 'data/study_folds.csv')
    added_folds = milk[['split_group_id']].drop_duplicates().assign(fold=2).sort_values('split_group_id')
    augmented_folds = pd.concat([folds, added_folds], ignore_index=True)
    validate_augmentation(base, milk, augmented, folds, augmented_folds)
    immutable_csv(output / 'data/augmented_training_manifest.csv', augmented)
    immutable_csv(output / 'data/augmented_study_folds.csv', augmented_folds)
    immutable_json(output / 'data/data_complete.json', {'status': 'complete',
        'origin_data_complete_sha256': file_hash(ORIGIN / 'data/data_complete.json'),
        'quality_complete_sha256': file_hash(output / 'quality/quality_complete.json'),
        'outputs_sha256': {name: file_hash(output / 'data' / name) for name in ALL_DATA_FILES},
        'preparation': 'Original data and evaluation splits byte-preserved; reviewed primary-cutaneous MILK fitting rows appended in separate augmented manifest and folds.',
        'opened_protected_images': False})
    original_plan = read_json(ORIGIN / 'experiment_plan.json')
    for name in ('baseline_verification.json', 'natural_canonical_scores.csv'):
        source = ORIGIN / 'baseline' / name
        previous.verified_copy(source, output / 'baseline' / name, original_plan['input_sha256'][relative(source)])
    augmented_fit = augmented.loc[augmented.study_role.eq('fit')].copy()
    weights = derive_base_source_weights(fitting)
    median = float(pd.to_numeric(fitting.age_approx, errors='coerce').median())
    proofs = {}
    for seed in SEEDS:
        kwargs = dict(seed=seed, head_epochs=2, fine_tune_epochs=4, steps_per_epoch=1000,
                      batch_size=4, metadata_age_median=median)
        control = make_policy(fitting, weights, **kwargs)
        candidate = sampling.make_policy(augmented_fit, weights, **kwargs)
        for arm, policy in [('control', control), ('candidate', candidate)]:
            immutable_json(output / 'policies' / f'{arm}_{seed}.json', policy)
            sampling.load_policy(output / 'policies' / f'{arm}_{seed}.json', fitting if arm == 'control' else augmented_fit)
        proofs[str(seed)] = {'base_policy_content_sha256': control['content_sha256'],
            'candidate_base_policy_matches': candidate['base_policy_content_sha256'] == control['content_sha256'],
            'class_and_diagnosis_positions_preserved': True, 'unreplaced_base_draws_preserved': True,
            'stage_draws': {stage: len(spec['draw_indices']) for stage, spec in candidate['stages'].items()},
            'stage_quotas': {stage: spec['replacement_quotas'] for stage, spec in candidate['stages'].items()}}
    runtime = shared.runtime_versions()
    external = shared.make_external_record(output, fitting, runtime)
    if not np.isclose(external['selected']['score'], .6498257839721254, rtol=0, atol=1e-12):
        raise ValueError('The predeclared cached-control inner reference changed.')
    immutable_json(output / 'prepared_sampling_proofs.json', proofs)
    return preflight, quality_inputs, external, runtime, proofs


def software_evidence(output):
    evidence = read_json(output / 'software_verification.json')
    if not evidence.get('checks') or any(row.get('passed') is not True or row.get('tests', 0) < 1 for row in evidence['checks']):
        raise ValueError('Passed pinned software checks required.')
    bindings = {relative(output / 'software_verification.json'): file_hash(output / 'software_verification.json')}
    for section in ('pretraining_source_sha256', 'reporting_source_sha256'):
        if not evidence.get(section):
            raise ValueError('Software source bindings missing.')
        for name, expected in evidence[section].items():
            if file_hash(project_path(name)) != expected:
                raise ValueError('Source changed after successful software checks: ' + name)
    if not set(CODE) <= set(evidence['pretraining_source_sha256']):
        raise ValueError('Software check omits study dependencies.')
    for section in ('logs_sha256', 'attempt_records_sha256'):
        if not evidence.get(section):
            raise ValueError('Software attempts/logs unbound.')
        for name, expected in evidence[section].items():
            path = (output / name).resolve()
            if not path.is_relative_to(output.resolve()) or file_hash(path) != expected:
                raise ValueError('Software attempt/log changed.')
            bindings[relative(path)] = expected
    return bindings


def prepare(output):
    software = software_evidence(output)
    preflight, quality_inputs, external, runtime, proofs = prepare_data(output)
    independent_path = output / 'preparation_verification.json'
    independent = read_json(independent_path)
    if independent.get('status') != 'passed' or independent.get('issues') != [] or not independent.get('checked_sha256'):
        raise ValueError('Independent quality/data/sampling preparation verification required.')
    bindings = merge_input_bindings({}, {relative(independent_path): file_hash(independent_path)})
    for name, expected in independent['checked_sha256'].items():
        if file_hash(project_path(name)) != expected:
            raise ValueError('Independently checked preparation changed.')
        merge_input_bindings(bindings, {name: expected})
    inputs = [output / 'data/data_complete.json', output / 'preflight_reference.json', output / 'prepared_sampling_proofs.json',
              output / 'baseline/baseline_verification.json', output / 'baseline/natural_canonical_scores.csv',
              output / 'seed_42/control/external_control.json', ROOT / '.keras/models/efficientnetv2-b1_notop.h5']
    inputs += [output / 'data' / name for name in ALL_DATA_FILES] + sorted((output / 'policies').glob('*.json'))
    historical = {}
    for name in ('siim_diversity_20261104', 'training_error_study_20261104', 'source_allocation_20261106',
                 'source_independence_20261106', 'budget_extension_20261106', 'positive_tail_20261106',
                 'bcn_border_20261106', 'bcn_aux_weight_20261106'):
        directory = ROOT / 'artifacts' / name
        verify_marker(directory, 'study_complete.json')
        result = read_json(directory / 'study_result.json')
        if result['decision'].get('accepted') is not False:
            raise ValueError('Completed experiment premise changed.')
        historical[name] = {'accepted': False, 'reason': result['decision'].get('reason'),
            'study_result_sha256': file_hash(directory / 'study_result.json')}
        inputs += [directory / 'study_complete.json', directory / 'study_result.json']
    merge_input_bindings(bindings, {relative(path): file_hash(path) for path in inputs})
    for values in (software, quality_inputs, external['files_sha256'], preflight['checked_sha256']):
        merge_input_bindings(bindings, values)
    amendment, amendment_bindings = pretraining_amendment(output)
    merge_input_bindings(bindings, amendment_bindings)
    path = output / 'experiment_plan.json'
    plan = {'version': 1, 'preregistered_at': read_json(path)['preregistered_at'] if path.exists() else now(),
        'hypothesis': 'Reviewed, histopathology-confirmed primary-cutaneous MILK dermoscopy may add discrimination of melanoma lookalikes absent from prior SIIM addition. A fixed diagnosis-matched25% substitution tests source diversity while preserving realized class and diagnosis exposure.',
        'single_changed_factor': 'Replace25% of each binary-class stage draw budget with reviewed MILK examples of the same auxiliary diagnosis. All binary/diagnosis positions and unreplaced base identities fixed; no loss, architecture, preprocessing or budget change.',
        'sampling_policy': {'version': sampling.VERSION, 'kind': sampling.KIND, 'fraction_each_binary_class': .25,
            'unsupported_diagnoses': 'UNKNOWN/mask0 draws remain unchanged; exact25% binary quota redistributed proportionally across supported actual source/diagnosis counts, with deterministic largest-remainder rounding.',
            'patient_control': 'Uniform recorded MILK lesion then photo within diagnosis. Missing MILK patient identifiers explicitly remain missing; no claim of complete patient independence.'},
        'diagnosis_loss_weights': {'control': .25, 'candidate': .25},
        'initialization': 'Fresh ImageNet only; full initial model/RNG fingerprint and unknown-metadata schema must match. Historical project checkpoint lineage is never an initializer.',
        'prior_completed_experiments': historical, 'pretraining_amendment': amendment,
        'prior_exclusions': 'No repeated frozen-classifier, fusion, ensemble, hard-negative weighting, source allocation, independence allocation, budget extension, positive-tail, border or auxiliary-weight search. Prior SIIM experiment did not supply this reviewed balanced diagnosis-matched source.',
        'input_sha256': bindings, 'code_sha256': {name: file_hash(ROOT / name) for name in CODE},
        'runtime': runtime, 'schedule_proofs': proofs,
        'pilot_seed': 42, 'conditional_repeat_seeds': [137, 314], 'maximum_new_training_runs': 5,
        'budget_per_run': {'head_epochs': 2, 'fine_epochs': 4, 'microbatches_per_epoch': 1000,
            'batch_size': 4, 'accumulation': 4, 'image_draws': 24000, 'nominal_optimizer_updates': 1500},
        'training_implementation': 'Unchanged train_multitask.py under isolated versioned sampler wrapper for both new arms; V1 delegates byte-for-byte to original sampler.',
        'compute_estimate': 'Local GTX1650 pilot30–60minutes; two conditional matched repeats add4runs, maximum5newruns. No paid services.',
        'process_timeout_seconds': 10800, 'minimum_free_bytes_before_each_new_run': 1000000000,
        'disk_policy': 'No historical or current checkpoint deletion. Stop with resumable artifacts if free-space guard fails.',
        'partitions': 'Original fit/selection and calibration/scoring grouped identities unchanged. MILK only in fit. No protected test/HIBA/external inference.',
        'selection': 'Best direct-head inner specificity@95% across complete head/fine stages; earliest stage/epoch ties.',
        'inner_gate': 'Strictly improve matched-control inner specificity before any new calibration/scoring inference. Fixed seed42 reference approximately0.6498257839721254.',
        'calibration': 'Global threshold fit only on calibration labels at97.5% empirical sensitivity, frozen before scoring; no source thresholds/blending.',
        'success': 'Original gates versus BOTH matched control and natural:>=20%fewerFP,>=95%sensitivity,no extra totalFN,higher accuracy/BA; each-source sensitivity loss<=3pp and extraFN<=1,specificity loss<=3pp. BCN specificity must strictly improve versus matched control.',
        'repeat_rule': 'Only fully passing pilot runs exactly matched seeds137/314. Complete both pairs; inner-rejected pairs receive no outer inference. Original robust repeat gates and BCN gain every seed.',
        'uncertainty': 'Original2000paired group-bootstrap replicates,seed20261104,separate calibration/scoring resampling with thresholdrefit; conditional on fitted models and reused development data.',
        'stopping': 'One fixed25%candidate. Any pilot gate failure ends training; otherwise exactlytwo matched repeatpairs. No fraction/threshold/seed/architecture fallback or unlimited search.',
        'postdecision_reporting': 'After immutable study_result and study_complete only, root may export selected-model predictions on the existing model_selection_manifest for descriptive by-source metrics and uncertainty. Selection-biased, no feedback into frozen decision, new candidate or threshold search. No outer inference on inner rejection.',
        'control_reuse': {'seed': 42, 'reference_record': relative(output / 'seed_42/control/external_control.json'),
            'reference_sha256': file_hash(output / 'seed_42/control/external_control.json'), 'new_training': False,
            'new_inference': False, 'outcome_based_control_selection': False, 'scored_cache_predates_current_threshold_freeze': True},
        'limitations': ['Development evidence only; existing validation and adaptive experiment history are reused.',
            'No certified independent confirmation cohort; MILK patient identities and some local hashes are missing.',
            'Conservative dHash quarantine does not prove every flagged image is duplicate, or every retained image is independent.',
            'AKIEC/SCC-in-situ→AK follows historical HAM convention; complete cross-source subtype harmonization is not established.',
            'Natural reference has different longer budget and historical validation selection; cached control is noncontemporaneous.',
            'MILK source/diagnosis/acquisition characteristics can still introduce shortcuts; inspect all source gates.',
            'No publication, release replacement or automatic promotion.'],
        'test_inference': False, 'independent_confirmation_eligible': False, 'automatic_promotion': False,
        'arguments': {str(seed): {arm: training_arguments(output, arm, seed) for arm in ('control', 'candidate')} for seed in SEEDS}}
    immutable_json(path, plan)
    if fingerprint(read_json(path)) != fingerprint(plan):
        raise ValueError('Saved plan fingerprint failed round-trip.')
    for name in CODE:
        previous.verified_copy(ROOT / name, output / 'code_snapshot' / name, plan['code_sha256'][name])
    return plan


def train_arm(output, plan, seed, arm):
    directory = output / f"seed_{seed}" / arm
    marker = directory / "training_complete.json"
    if marker.exists():
        return project_path(verify_marker(directory, marker.name)["run_dir"])
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) > 1:
        raise ValueError("Ambiguous resumable run.")
    script = "train_milk_diversity.py"
    if shutil.disk_usage(output).free < plan["minimum_free_bytes_before_each_new_run"]:
        raise ValueError("Insufficient workspace free space; no checkpoints deleted.")
    command = [sys.executable, str(ROOT / script), *plan["arguments"][str(seed)][arm]]
    if runs:
        command += ["--resume-run-dir", str(runs[0])]
    duration = child_run(output, f"seed{seed}_{arm}_training", command, directory / "training.log", plan)
    runs = sorted((directory / "training").glob("run_*"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one completed training run.")
    run = runs[0]
    immutable_json(directory / "selection.json", shared.select_checkpoint(run, 4))
    artifacts = [p for p in run.rglob("*") if p.is_file() and p.suffix in {".json", ".csv", ".keras", ".h5"}]
    artifacts += [directory / "selection.json", directory / "training.attempts.json"]
    save_json(marker, {"completed_at": now(), "run_dir": str(run), "last_attempt_runtime_seconds": duration,
        "outputs_sha256": {str(p.relative_to(directory)): file_hash(p) for p in artifacts}})
    return run


def verify_inference(destination, run, manifest, selected, arm, plan):
    result = legacy.verify_inference(destination, run, manifest, selected)
    recipe = read_json(destination / "inference_plan.json")
    config = read_json(run / "run_config.json")
    if config.get("diagnosis_loss_weight") != plan["diagnosis_loss_weights"][arm]:
        raise ValueError("Inference checkpoint has the wrong supervised auxiliary loss.")
    if recipe.get("run_config_sha256") != file_hash(run / "run_config.json"):
        raise ValueError("Inference does not bind its exact training configuration.")
    if any(key in config for key in ("auxiliary_treatment", "auxiliary_training_wrapper_sha256", "border_treatment")):
        raise ValueError("Both arms must use the original trainer without an adapter.")
    return result


def run_pair(output, plan, seed):
    check_frozen(plan)
    pair = output / f"seed_{seed}"
    record = shared.external_control(output, plan) if seed == 42 else None
    if (pair / "pair_complete.json").exists():
        verify_marker(pair, "pair_complete.json")
        report = read_json(pair / "report.json")
        if report.get("seed") != seed or report.get("plan_fingerprint") != fingerprint(plan):
            raise ValueError("Completed pair belongs to a different seed or frozen plan.")
        return report
    runs = {"control": project_path(record["run_dir"], ORIGIN) if record else train_arm(output, plan, seed, "control"),
        "candidate": train_arm(output, plan, seed, "candidate")}
    initial = [read_json(run / "model_initialization.json") for run in runs.values()]
    schemas = [read_json(run / "metadata_schema.json") for run in runs.values()]
    if initial[0] != initial[1] or schemas[0] != schemas[1]:
        raise ValueError("Matched initialization or unknown metadata differs.")
    immutable_json(pair / "matched_initialization.json", {"identical": True, "initialization": initial[0],
        "metadata_schema_sha256": file_hash(runs["control"] / "metadata_schema.json"), "control_is_external": record is not None})
    gate = shared.inner_selection_gate(pair, record)
    fresh_arms = ("candidate",) if record else ("control", "candidate")
    if not gate["passed"]:
        if any((pair / arm / role).exists() for arm in fresh_arms for role in ("calibration", "scoring")):
            raise ValueError("Inner-rejected pair has outer inference artifacts.")
        report = {"seed": seed, "plan_fingerprint": fingerprint(plan), "pilot_success": False,
            "inner_selection_gate_passed": False, "outer_evaluation_skipped": True,
            "original_primary_gates_passed": False, "bcn_specificity_strictly_higher_vs_control": None,
            "reason": "Candidate did not strictly improve matched-control inner specificity at95% sensitivity.",
            "selection_gate": gate, "comparisons": {}, "control_reuse": {"external": record is not None,
                "new_training": record is None, "new_inference": False, "scored_cache_predates_current_threshold_freeze": record is not None}}
        save_json(pair / "report.json", report)
        names = ["report.json", "inner_selection_gate.json", "matched_initialization.json"]
        names += [f"{arm}/{name}" for arm in fresh_arms for name in ("selection.json", "training_complete.json")]
    else:
        for role in ("calibration", "scoring"):
            for arm in fresh_arms:
                run = runs[arm]; destination = pair / arm / role
                selected = read_json(pair / arm / "selection.json")["selected"]
                manifest = output / "data" / ("calibration_manifest.csv" if role == "calibration" else "scored_manifest.csv")
                if role == "scoring":
                    previous.bind_scoring_policy(pair, arm)
                if not (destination / "inference_complete.json").exists():
                    script = "evaluate_siim_diversity_gpu.py"
                    command = [sys.executable, str(ROOT / script), "--model", selected["checkpoint"],
                        "--expected-model-sha256", selected["sha256"], "--run-dir", str(run), "--manifest", str(manifest),
                        "--output", str(destination), "--seed", str(seed)]
                    child_run(output, f"seed{seed}_{arm}_{role}", command, pair / arm / f"{role}.log", plan)
                verify_inference(destination, run, manifest, selected, arm, plan)
            if role == "calibration":
                calibration = shared.combine_scores(output, seed, role, record)
                thresholds = {arm: fit_recall_threshold(calibration.target, calibration[arm], .975) for arm in ARMS}
                shared.freeze_policy(pair, output / "data/calibration_manifest.csv", thresholds, record)
        if record:
            shared.verify_external_record(record)
        scoring = shared.combine_scores(output, seed, "scoring", record)
        report, decisions = previous.evaluate_candidate(calibration, scoring)
        if report["thresholds"] != read_json(pair / "frozen_operating_policy.json")["thresholds"]:
            raise ValueError("Scoring changed the frozen threshold.")
        add_bcn_gate(report)
        report.update(seed=seed, plan_fingerprint=fingerprint(plan), inner_selection_gate_passed=True,
            outer_evaluation_skipped=False, selection_gate=gate,
            control_reuse={"external": record is not None, "new_training": record is None,
                "new_inference": record is None, "scored_cache_predates_current_threshold_freeze": record is not None},
            hypothesis=plan["hypothesis"])
        save_json(pair / "report.json", report)
        save_csv(calibration, pair / "calibration_scores.csv"); save_csv(scoring, pair / "scoring_scores.csv")
        save_csv(decisions, pair / "scored_decisions.csv")
        names = ["report.json", "calibration_scores.csv", "scoring_scores.csv", "scored_decisions.csv",
            "frozen_operating_policy.json", "matched_initialization.json", "inner_selection_gate.json"]
        names += [f"{arm}/{name}" for arm in fresh_arms for name in ("selection.json", "training_complete.json",
            "calibration/inference_complete.json", "scoring/inference_complete.json", "calibration.attempts.json",
            "scoring.attempts.json", "scoring_policy_binding.json")]
    if record:
        names.append("control/external_control.json")
    save_json(pair / "pair_complete.json", {"completed_at": now(), "seed": seed,
        "inner_selection_gate_passed": gate["passed"], "outer_evaluation_skipped": not gate["passed"],
        "outputs_sha256": {name: file_hash(pair / name) for name in names},
        "external_input_hashes_bound_by_plan": record is not None})
    return report


def write_study_completion(output, plan, reports):
    # Quality completion uses project-relative leaves, unlike training markers.
    # Bind it as an input (already covered by frozen plan checks), so the legacy
    # recursive output-marker reader does not resolve it relative to quality/.
    quality = output / 'quality/quality_complete.json'
    quality_name = relative(quality)
    expected = plan['input_sha256'][quality_name]
    if file_hash(quality) != expected:
        raise ValueError('Frozen quality completion changed before study completion.')
    names = ['experiment_plan.json', 'study_result.json', 'preflight_reference.json', 'data/data_complete.json',
             'preparation_verification.json', 'prepared_sampling_proofs.json', 'seed_42/control/external_control.json']
    names += [f'seed_{seed}/pair_complete.json' for seed in reports] + [f'code_snapshot/{name}' for name in CODE]
    save_json(output / 'study_complete.json', {'status': 'complete', 'completed_at': now(),
        'outputs_sha256': {name: file_hash(output / name) for name in names},
        'quality_input_sha256': {quality_name: expected},
        'external_inputs': 'Historical control and root-relative quality evidence remain at original paths; SHA-bound by plan.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args(); output = args.output.resolve()
    if args.data_only:
        prepare_data(output); return
    if args.prepare_only:
        prepare(output); return
    import fcntl
    from run_foundation_experiment import assert_idle
    with (ROOT / "artifacts/recovery_pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_idle(); started = time.monotonic()
        try:
            plan = prepare(output); check_frozen(plan)
            if (output / "study_complete.json").exists():
                verify_marker(output, "study_complete.json")
                print("Bounded MILK diversity study already complete.", flush=True); return
            reports = {42: run_pair(output, plan, 42)}
            if reports[42]["pilot_success"]:
                for seed in SEEDS[1:]:
                    reports[seed] = run_pair(output, plan, seed)
                if any(report["outer_evaluation_skipped"] for report in reports.values()):
                    decision = {"accepted": False, "robust_development_success": False,
                        "reason": "A repeat failed inner selection; both repeat training pairs completed and rejected pairs received no outer inference."}
                else:
                    decision = repeated_decision(reports)
            else:
                reason = "Pilot failed inner selection; no new outer inference or repeat training."
                if not reports[42]["outer_evaluation_skipped"]:
                    reason = "Pilot failed an original scored primary gate or the additional BCN-specificity gate; conditional repeats not run."
                decision = {"accepted": False, "reason": reason, "comparisons": reports[42]["comparisons"]}
            save_json(output / "study_result.json", {"decision": decision, "completed_seeds": list(reports),
                "unattempted_seeds": [seed for seed in SEEDS if seed not in reports], "external_control_seed": 42,
                "unscored_seeds": [seed for seed, report in reports.items() if report["outer_evaluation_skipped"]],
                "independent_confirmation": False, "automatic_promotion": False,
                "last_driver_runtime_seconds": time.monotonic() - started})
            write_study_completion(output, plan, reports)
            save_json(output / "status.json", {"status": "complete", "updated_at": now(), "completed_seeds": list(reports)})
            print(json.dumps(read_json(output / "study_result.json"), indent=2), flush=True)
        except BaseException as error:
            save_json(output / "status.json", {"status": "failed", "updated_at": now(), "error": str(error)})
            raise


if __name__ == "__main__":
    main()
