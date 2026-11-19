"""Two fresh-ImageNet, group-held-out audits of the frozen fitting pool only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from artifact_io import save_csv
from compare_model_runs import file_hash
from controlled_sampling import derive_base_source_weights, make_policy
from development_evaluation import fit_recall_threshold
from foundation_common import ROOT, save_json
from run_siim_diversity_study import (now, read_json, immutable_json, verify_marker,
    child_run, select_checkpoint, training_arguments, check_frozen)

OUTPUT = ROOT / 'artifacts/training_error_study_20261104/audit'
ORIGINAL = ROOT / 'artifacts/siim_diversity_20261104/data'
CODE = ('run_training_only_audit.py', 'evaluate_training_only_audit_gpu.py',
    'audit_training_errors_20261104.py', 'train_multitask.py', 'controlled_sampling.py',
    'run_siim_diversity_study.py', 'evaluate_siim_diversity_gpu.py',
    'training_provenance.py', 'training_callback_state.py', 'lesion_sampling.py',
    'targeted_sampling.py', 'operating_policy.py', 'development_evaluation.py',
    'foundation_common.py', 'artifact_io.py', 'compare_model_runs.py',
    'run_clean_panderm_review.py', 'run_foundation_experiment.py', 'run_wsl_python.sh',
    'launch_training_only_audit.sh')

def audit_partitions(frame):
    if frame.empty or not frame.study_role.eq('fit').all() or not frame.original_fold.isin([2, 3, 4]).all():
        raise ValueError('Audit may use only the previously frozen original fitting pool.')
    if frame.duplicated(['source','image_id']).any() or frame.sha256.duplicated().any():
        raise ValueError('Audit contains duplicate image identities or byte hashes.')
    for key in ('lesion_id','sha256','image_id'):
        if frame.groupby(key).split_group_id.nunique().gt(1).any():
            raise ValueError('An audit identity crosses split groups.')
    if frame.groupby('split_group_id').source.nunique().gt(1).any():
        raise ValueError('An audit group crosses sources.')
    known=frame.loc[frame.patient_id.notna()]
    if known.groupby(['source','patient_id']).split_group_id.nunique().gt(1).any():
        raise ValueError('A known audit patient crosses split groups.')
    groups = frame.groupby('split_group_id').agg(source=('source', 'first'), target=('target', 'max')).reset_index()
    groups = groups.sort_values('split_group_id').reset_index(drop=True)
    strata = groups.source + '::' + groups.target.astype(str)
    result = []
    for fold, (other, held) in enumerate(StratifiedKFold(2, shuffle=True, random_state=20261104).split(groups, strata)):
        complement = groups.iloc[other]
        train, selection = train_test_split(complement, test_size=.2, random_state=20261104 + fold,
            stratify=complement.source + '::' + complement.target.astype(str))
        held = groups.iloc[held]
        group_sets = [set(f.split_group_id) for f in (train, selection, held)]
        if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Audit fold groups overlap.')
        pieces = {}
        for name, group_set in zip(('train', 'selection', 'oof'), group_sets):
            pieces[name] = frame.loc[frame.split_group_id.isin(group_set)].sort_values(['source','image_id']).copy()
        result.append(pieces)
    if set(result[0]['oof'].split_group_id) & set(result[1]['oof'].split_group_id):
        raise ValueError('OOF groups overlap.')
    return result

def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    verify_marker(ORIGINAL, 'data_complete.json')
    original = pd.read_csv(ORIGINAL / 'base_training_manifest.csv', low_memory=False)
    frame = original.loc[original.study_role.eq('fit')].copy()
    fit_path = output / 'fit_manifest.csv'
    if fit_path.exists():
        old = pd.read_csv(fit_path, low_memory=False)
        pd.testing.assert_frame_equal(old, frame.reset_index(drop=True), check_dtype=False)
    else:
        save_csv(frame, fit_path)
    inputs = [fit_path, ORIGINAL / 'data_complete.json', ORIGINAL / 'base_training_manifest.csv',
              ROOT / '.keras/models/efficientnetv2-b1_notop.h5']
    arguments = {}
    for fold, pieces in enumerate(audit_partitions(frame)):
        directory = output / f'fold_{fold}'
        directory.mkdir(exist_ok=True)
        for name, rows in pieces.items():
            path = directory / f'{name}_manifest.csv'
            rows = rows.assign(audit_role=name)
            if not path.exists():
                save_csv(rows, path)
            else:
                pd.testing.assert_frame_equal(pd.read_csv(path, low_memory=False), rows.reset_index(drop=True), check_dtype=False)
            inputs.append(path)
        # The held-out fitting fold occupies trainer test slot 0, with finalization disabled.
        # It is NOT the project's original test cohort and is never used for training/selection.
        assignments = pd.concat([p[['split_group_id']].drop_duplicates().assign(fold=f)
            for p, f in ((pieces['train'], 2), (pieces['selection'], 5), (pieces['oof'], 0))])
        folds_path = directory / 'folds.csv'
        if not folds_path.exists(): save_csv(assignments, folds_path)
        else: pd.testing.assert_frame_equal(pd.read_csv(folds_path), assignments.reset_index(drop=True), check_dtype=False)
        inputs.append(folds_path)
        train = pieces['train']
        median = float(pd.to_numeric(train.age_approx, errors='coerce').median())
        policy = make_policy(train, derive_base_source_weights(train), seed=42 + fold,
            head_epochs=2, fine_tune_epochs=4, steps_per_epoch=1000, batch_size=4, metadata_age_median=median)
        policy_path = directory / 'sampling_policy.json'
        immutable_json(policy_path, policy)
        inputs.append(policy_path)
        args = training_arguments(output, 'control', 42 + fold)
        def replace(flag, value): args[args.index(flag)+1] = str(value)
        replace('--manifest', fit_path)
        replace('--fold-assignments', folds_path)
        replace('--output-root', directory / 'training')
        replace('--sampling-policy-file', policy_path)
        arguments[str(fold)] = args
    plan_path = output / 'audit_plan.json'
    from audit_training_errors_20261104 import RULES
    plan = {'version': 1, 'preregistered_at': read_json(plan_path)['preregistered_at'] if plan_path.exists() else now(),
        'purpose': 'Training-only diagnostic audit; choose at most one controlled intervention before calibration/scored access.',
        'prediction_provider': 'fresh_imagenet_b1_group_oof', 'project_warm_start': False,
        'partition': 'Two source/any-MEL stratified fitting-group folds; each complement has its own grouped 80/20 gradient fitting / checkpoint selection split.',
        'fold_seed': 20261104, 'seeds': [42,43], 'images': len(frame), 'lesion_ids': int(frame.lesion_id.nunique()),
        'budget_per_fold': {'head_epochs':2,'fine_epochs':4,'steps_per_epoch':1000,'batch_size':4,'accumulation':4},
        'selection': 'Same direct-head specificity@95 selection metric, only inner-complement selection groups; no OOF group used.',
        'diagnostic_threshold': '95% empirical sensitivity on each inner selection pool only; descriptive audit, not final study policy.',
        'audit_rules': RULES, 'arguments': arguments,
        'compute_estimate': 'Two training runs approximately60min plus20-35min inference/data checks on local GTX1650; no paid services.',
        'stopping': 'Exactly two OOF models, one fixed partition and recipe; no seed/model/threshold search.',
        'process_timeout_seconds':10800,
        'input_sha256': {str(p.relative_to(ROOT)):file_hash(p) for p in inputs},
        'code_sha256': {name:file_hash(ROOT/name) for name in CODE},
        'original_validation_or_test_inference':False,
        'limitations':['Training development diagnostics, not independent confirmation.',
            'Patient groups used where identified; missing patient IDs use lesion IDs; DERM lesion IDs are image proxies.',
            'Short-budget OOF models differ from full natural reference and do not estimate its exact errors.']}
    immutable_json(plan_path, plan)
    snapshot = output / 'code_snapshot'
    snapshot.mkdir(exist_ok=True)
    for name in CODE:
        p = snapshot/name
        if p.exists() and file_hash(p) != plan['code_sha256'][name]: raise ValueError('Audit snapshot changed.')
        if not p.exists(): shutil.copyfile(ROOT/name,p)
    return plan

def run_fold(output, plan, fold):
    directory = output / f'fold_{fold}'
    marker = directory/'training_complete.json'
    if marker.exists():
        complete = verify_marker(directory, marker.name)
        run = Path(complete['run_dir'])
    else:
        runs = sorted((directory/'training').glob('run_*'))
        if len(runs)>1: raise ValueError('Ambiguous audit resume.')
        command = [sys.executable, str(ROOT/'train_multitask.py'), *plan['arguments'][str(fold)]]
        if runs: command += ['--resume-run-dir',str(runs[0])]
        elapsed = child_run(output, f'fold_{fold}_training', command, directory/'training.log',plan)
        runs = sorted((directory/'training').glob('run_*'))
        if len(runs)!=1: raise ValueError('Missing audit training run.')
        run=runs[0]
        immutable_json(directory/'selection.json',select_checkpoint(run))
        files=[p for p in run.rglob('*') if p.is_file() and p.suffix in {'.json','.csv','.keras','.h5'}]
        files += [directory/'selection.json',directory/'training.attempts.json']
        save_json(marker,{'completed_at':now(),'run_dir':str(run),'runtime_seconds':elapsed,
            'outputs_sha256':{str(p.relative_to(directory)):file_hash(p) for p in files}})
    selected=read_json(directory/'selection.json')['selected']
    for role in ('selection','oof'):
        destination=directory/role
        if (destination/'inference_complete.json').exists():
            verify_marker(destination,'inference_complete.json')
            continue
        command=[sys.executable,str(ROOT/'evaluate_training_only_audit_gpu.py'),
            '--model',selected['checkpoint'],'--expected-model-sha256',selected['sha256'],
            '--run-dir',str(run),'--manifest',str(directory/f'{role}_manifest.csv'),
            '--output',str(destination),'--seed',str(42+fold),'--audit-root',str(output)]
        child_run(output,f'fold_{fold}_{role}',command,directory/f'{role}.log',plan)
        verify_marker(destination,'inference_complete.json')
    selection=pd.read_csv(directory/'selection/predictions.csv')
    threshold=fit_recall_threshold(selection.target,selection.direct_probability,.95)
    prediction=pd.read_csv(directory/'oof/predictions.csv').assign(oof_fold=fold,audit_threshold=threshold)
    prediction['prediction']=(prediction.direct_probability>=threshold).astype(int)
    images=pd.read_csv(directory/'oof/image_predictions.csv').assign(oof_fold=fold)
    evidence={'fold':fold,'training_manifest':f'fold_{fold}/train_manifest.csv',
        'selection_manifest':f'fold_{fold}/selection_manifest.csv','scored_manifest':f'fold_{fold}/oof_manifest.csv',
        'checkpoint_path':selected['checkpoint'],'checkpoint_sha256':selected['sha256'],
        'initialization':'imagenet','training_complete_path':f'fold_{fold}/training_complete.json',
        'training_complete_sha256':file_hash(marker),'diagnostic_threshold':threshold,
        'selection_predictions_sha256':file_hash(directory/'selection/predictions.csv'),
        'oof_inference_complete_sha256':file_hash(directory/'oof/inference_complete.json')}
    return prediction,images,evidence

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args(); output=args.output.resolve()
    if args.prepare_only:
        prepare(output); return
    import fcntl
    from run_foundation_experiment import assert_idle
    with (ROOT/'artifacts/recovery_pilot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert_idle()
        started=time.monotonic()
        try:
            plan=prepare(output)
            parts=[run_fold(output,plan,fold) for fold in (0,1)]
            check_frozen(plan)
            save_csv(pd.concat([p[0] for p in parts],ignore_index=True),output/'oof_predictions.csv')
            save_csv(pd.concat([p[1] for p in parts],ignore_index=True),output/'oof_image_predictions.csv')
            save_json(output/'oof_evidence.json',{'folds':[p[2] for p in parts],
                'prediction_provider':'fresh_imagenet_b1_group_oof','project_warm_start':False,
                'audit_plan_sha256':file_hash(output/'audit_plan.json'),'runtime_seconds':time.monotonic()-started})
            save_json(output/'status.json',{'status':'oof_complete','updated_at':now()})
            print('OOF predictions complete; training-only descriptor/error analysis follows.',flush=True)
        except BaseException as error:
            save_json(output/'status.json',{'status':'failed','error':str(error),'updated_at':now()})
            raise

if __name__=='__main__': main()
