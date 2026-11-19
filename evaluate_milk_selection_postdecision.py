"""Fixed selected-checkpoint diagnostics on inner selection only, after a failed gate.

Never feeds back into the completed study decision. No calibration, scored, test,
HIBA, new MILK images or external-cohort images are accepted by this worker.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import evaluate_siim_diversity_gpu as gpu
from foundation_common import ROOT, fingerprint, runtime_path, save_json, save_chunk, read_chunk
from artifact_io import save_csv
from compare_model_runs import file_hash
from development_evaluation import confusion_metrics

ORIGIN = ROOT / 'artifacts/training_error_study_20261104'
STUDY = ROOT / 'artifacts/milk_diversity_20261107'
CODE = tuple(dict.fromkeys((*gpu.CODE, 'evaluate_milk_selection_postdecision.py',
                           'test_evaluate_milk_selection_postdecision.py', 'development_evaluation.py')))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def guard(study, seed):
    study = Path(study).resolve()
    if study != STUDY.resolve() or seed not in (42, 137, 314):
        raise ValueError('Only the preregistered MILK study and seeds are supported.')
    complete, result, plan = (read(study / f'{name}.json') for name in ('study_complete', 'study_result', 'experiment_plan'))
    if complete.get('status') != 'complete' or seed not in result.get('completed_seeds', []):
        raise ValueError('Diagnostics require the frozen completed study decision.')
    for name, expected in complete['outputs_sha256'].items():
        if file_hash(study / name) != expected:
            raise ValueError('Completed study evidence changed: ' + name)
    pair_dir = study / f'seed_{seed}'
    pair_marker = read(pair_dir / 'pair_complete.json')
    for name, expected in pair_marker['outputs_sha256'].items():
        if file_hash(pair_dir / name) != expected:
            raise ValueError('Completed pair evidence changed: ' + name)
    for arm in ('control', 'candidate'):
        directory = ORIGIN / 'seed_42/control' if seed == 42 and arm == 'control' else pair_dir / arm
        completion = read(directory / 'training_complete.json')
        for name, expected in completion['outputs_sha256'].items():
            if file_hash(directory / name) != expected:
                raise ValueError('Completed training evidence changed: ' + name)
        if seed == 42 and arm == 'control':
            external = read(pair_dir / 'control/external_control.json')
            if external['files_sha256'].get(str((directory/'training_complete.json').relative_to(ROOT)).replace('\\','/')) != file_hash(directory/'training_complete.json'):
                raise ValueError('Reused control completion lacks its original binding.')
    pair = read(study / f'seed_{seed}/report.json')
    if pair.get('outer_evaluation_skipped') is not True or pair.get('pilot_success') is not False:
        raise ValueError('These diagnostics are only for an inner-rejected pair.')
    if pair['plan_fingerprint'] != fingerprint(plan):
        raise ValueError('Pair is not bound to the frozen plan.')
    for name in CODE:
        if plan['code_sha256'].get(name) != file_hash(ROOT / name):
            raise ValueError('Postdecision diagnostic code was not frozen: ' + name)
    return {str(study / f'{name}.json'): file_hash(study / f'{name}.json')
            for name in ('study_complete', 'study_result', 'experiment_plan')}


def validate_selection(frame, original):
    required = gpu.IDENTITY + ['study_role', 'original_fold']
    if frame.empty or not set(required) <= set(frame) or frame[required].isna().any().any():
        raise ValueError('Incomplete selection identities.')
    if not frame.study_role.eq('model_selection').all() or not frame.original_fold.ge(2).all():
        raise ValueError('Only original-training inner selection is permitted.')
    if set(frame.source) != {'HAM10000', 'BCN20000', 'DERM12345'}:
        raise ValueError('Unexpected selection source.')
    if frame.duplicated(['source', 'image_id']).any() or frame.sha256.duplicated().any():
        raise ValueError('Duplicate selection image identity.')
    a = frame[required].astype(str).sort_values(['source', 'image_id']).reset_index(drop=True)
    b = original[required].astype(str).sort_values(['source', 'image_id']).reset_index(drop=True)
    if not a.equals(b):
        raise ValueError('Selection differs from the entire original frozen selection cohort.')
    if not frame.target.isin([0, 1]).all() or not frame.target.eq(frame.diagnosis.eq('MEL').astype(int)).all():
        raise ValueError('Selection labels disagree.')
    return frame.sort_values(['source', 'image_id']).reset_index(drop=True)


def load_selection(study):
    manifest = study / 'data/model_selection_manifest.csv'
    original = ORIGIN / 'data/model_selection_manifest.csv'
    origin_marker = read(ORIGIN / 'data/data_complete.json')
    marker = read(study / 'data/data_complete.json')
    for path, record in ((manifest, marker), (original, origin_marker)):
        if record['outputs_sha256'].get(path.name) != file_hash(path):
            raise ValueError('Unbound selection manifest.')
    if file_hash(manifest) != file_hash(original):
        raise ValueError('Selection split changed.')
    return manifest, validate_selection(pd.read_csv(manifest), pd.read_csv(original))


def arm_record(study, seed, arm):
    directory = study / f'seed_{seed}' / arm
    if seed == 42 and arm == 'control':
        directory = ORIGIN / 'seed_42/control'
    selection = read(directory / 'selection.json')['selected']
    run = runtime_path(read(directory / 'training_complete.json')['run_dir'])
    model = runtime_path(selection['checkpoint'])
    if model.parent.resolve() != run.resolve() or file_hash(model) != selection['sha256']:
        raise ValueError('Selected checkpoint identity changed.')
    history = pd.read_csv(run / 'training_history.csv')
    row = history[history.stage.eq(selection['stage']) & (history.epoch + 1).eq(selection['epoch_one_based'])]
    if len(row) != 1:
        raise ValueError('Selected epoch is ambiguous.')
    threshold = float(row.iloc[0].val_lesion_threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid logged selection threshold.')
    return model, run, selection, threshold


def validate_config(config):
    if (config.get('binary_target') != 'melanoma' or config.get('image_size') != 300
            or tuple(config.get('diagnoses', ())) != gpu.DIAGNOSES
            or config.get('training_metadata_policy') != 'unknown'
            or config.get('mixed_precision_policy') != 'mixed_float16'):
        raise ValueError('Unexpected inference recipe or diagnosis order.')


def validate_cached_plan(plan, bindings, selected, manifest_sha, threshold):
    expected = dict(decision_input_sha256=bindings, model_sha256=selected['sha256'],
        selected=selected, manifest_sha256=manifest_sha, logged_selection_threshold=threshold,
        threshold_refitted=False, decision_feedback=False, study_role='model_selection')
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError('Cached diagnostic plan differs from current selected arm or frozen decision.')


def infer(study, seed, arm):
    bindings = guard(study, seed)
    manifest, frame = load_selection(study)
    model_path, run, selected, threshold = arm_record(study, seed, arm)
    config = read(run / 'run_config.json')
    validate_config(config)
    import tensorflow as tf
    import train_multitask as training
    runtime = training.configure_runtime('on')
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('Pinned GPU runtime required.')
    training.set_random_seeds(seed); tf.config.experimental.enable_op_determinism()
    schema = read(run / 'metadata_schema.json')
    encoder = gpu.unknown_metadata_encoder(schema, training.MetadataEncoder)
    output = study / f'postdecision_selection/seed_{seed}/{arm}'
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(version=1, scope='postdecision_inner_selection_only', decision_input_sha256=bindings,
        model_sha256=selected['sha256'], selected=selected, run_config_sha256=file_hash(run/'run_config.json'),
        metadata_schema_sha256=file_hash(run/'metadata_schema.json'), manifest_sha256=file_hash(manifest),
        study_role='model_selection', images=len(frame), seed=seed, batch_size=4, image_size=300, views=1,
        metadata='unknown using saved median', direct_aggregation='sigmoid_mean_clipped_logit', clip=1e-6,
        diagnosis_aggregation='arithmetic_mean', chunk_images=gpu.CHUNK_IMAGES, tensorflow_version=tf.__version__,
        keras_version=tf.keras.__version__, mixed_precision_policy=runtime['mixed_precision_policy'],
        logged_selection_threshold=threshold, threshold_refitted=False, code_sha256={n:file_hash(ROOT/n) for n in CODE},
        calibration_scored_test_hiba_access=False, decision_feedback=False)
    plan_path=output/'inference_plan.json'
    if plan_path.exists() and read(plan_path)!=plan:
        raise ValueError('Existing diagnostics bind different inputs.')
    if (output/'inference_complete.json').exists():
        return gpu.verify_completed(output, plan)
    save_json(plan_path, plan)
    (output/'code_snapshot').mkdir(exist_ok=True)
    for name, expected in plan['code_sha256'].items():
        dest=output/'code_snapshot'/name
        if dest.exists() and file_hash(dest)!=expected: raise ValueError('Changed source snapshot.')
        if not dest.exists(): shutil.copyfile(ROOT/name,dest)
    model=tf.keras.models.load_model(model_path,compile=False)
    chunks=[]; names=[]
    for start in range(0,len(frame),gpu.CHUNK_IMAGES):
        rows=frame.iloc[start:start+gpu.CHUNK_IMAGES]; path=output/f'images_{start:06d}.npz'
        key=gpu.chunk_key(plan,start,rows); gpu.verify_image_bytes(rows)
        if path.exists(): values=read_chunk(path,key,len(rows),9)
        else:
            ds=training.build_dataset(gpu.prepare_training_frame(rows),encoder,image_size=300,batch_size=4,
                training=False,data_workers=2,seed=seed,prefetch_batches=1,mask_metadata=True)
            direct,diagnosis=training.unpack_predictions(model,model.predict(ds,verbose=0))
            values=gpu.validate_probabilities(np.column_stack((direct,diagnosis)),len(rows))
            gpu.verify_image_bytes(rows); save_chunk(path,values,key)
        chunks.append(values); names.append(path.name)
        print(f'{arm} selection: {start+len(rows)}/{len(frame)}',flush=True)
    values=np.concatenate(chunks)
    save_csv(gpu.lesion_predictions(frame,values,training.aggregate_predictions_by_lesion),output/'predictions.csv')
    images=frame[gpu.IDENTITY+['study_role']].copy(); images['direct_probability']=values[:,0]
    save_csv(images,output/'image_predictions.csv')
    if guard(study,seed)!=bindings or file_hash(model_path)!=selected['sha256']:
        raise ValueError('Decision or checkpoint changed during diagnostics.')
    names += ['inference_plan.json','predictions.csv','image_predictions.csv',*[f'code_snapshot/{n}' for n in CODE]]
    marker=dict(completed_at=gpu.now(),plan_fingerprint=fingerprint(plan),images=len(frame),
        study_role='model_selection',decision_feedback=False,outputs_sha256={n:file_hash(output/n) for n in names})
    save_json(output/'inference_complete.json',marker)
    return marker


def summarize(study, seed):
    bindings=guard(study,seed); parts=[]; thresholds={}; inference_bindings={}
    manifest, _ = load_selection(study)
    for arm in ('control','candidate'):
        out=study/f'postdecision_selection/seed_{seed}/{arm}'
        plan=read(out/'inference_plan.json'); gpu.verify_completed(out,plan)
        _, run, selected, threshold = arm_record(study, seed, arm)
        validate_config(read(run/'run_config.json'))
        validate_cached_plan(plan, bindings, selected, file_hash(manifest), threshold)
        thresholds[arm]=plan['logged_selection_threshold']
        frame=pd.read_csv(out/'predictions.csv')
        keep=['source','lesion_id','split_group_id','target']
        parts.append(frame[keep+['direct_probability']].rename(columns={'direct_probability':arm}))
        inference_bindings[str(out/'inference_complete.json')]=file_hash(out/'inference_complete.json')
    data=parts[0].merge(parts[1],on=keep,validate='one_to_one',how='outer',indicator=True)
    if not data._merge.eq('both').all(): raise ValueError('Diagnostic arms do not align.')
    data=data.drop(columns='_merge'); result={}
    rng=np.random.default_rng(20261107)
    for label,part in [('ALL',data),*list(data.groupby('source',sort=True))]:
        points={a:confusion_metrics(part.target,part[a].ge(thresholds[a]),part[a]) for a in thresholds}
        groups=[g.index.to_numpy() for _,g in part.groupby('split_group_id',sort=True)]
        diffs={k:[] for k in ('sensitivity','specificity','accuracy','balanced_accuracy')}
        for _ in range(2000):
            draw=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            sampled=part.loc[draw]; truth=sampled.target.to_numpy(int)
            if len(np.unique(truth))<2: continue
            vals={}
            for arm in thresholds:
                call=sampled[arm].to_numpy()>=thresholds[arm]
                sen=float(call[truth==1].mean()); spe=float((~call[truth==0]).mean())
                vals[arm]=dict(sensitivity=sen,specificity=spe,accuracy=float((call==truth).mean()),balanced_accuracy=(sen+spe)/2)
            for key in diffs: diffs[key].append(vals['candidate'][key]-vals['control'][key])
        intervals={k:dict(lower_95=float(np.quantile(v,.025)),upper_95=float(np.quantile(v,.975)),valid_replicates=len(v)) for k,v in diffs.items()}
        result[label]=dict(metrics=points,paired_difference_intervals=intervals)
    report=dict(seed=seed,scope='selection-biased descriptive results only',decision_feedback=False,
        thresholds=thresholds,thresholds_from_selected_epoch_logs=True,thresholds_refitted=False,
        bootstrap=dict(requested_replicates=2000,seed=20261107,unit='recorded split_group_id',
        interpretation='Conditional descriptive intervals at logged inner thresholds; same cohort selected checkpoint and operating point; not unbiased confirmation.'),
        slices=result,decision_input_sha256=bindings,inference_complete_sha256=inference_bindings)
    out=study/f'postdecision_selection/seed_{seed}'
    save_json(out/'descriptive_report.json',report)
    save_csv(data,out/'paired_predictions.csv')
    save_json(out/'diagnostics_complete.json',dict(status='complete',decision_feedback=False,
        outputs_sha256={n:file_hash(out/n) for n in ('descriptive_report.json','paired_predictions.csv')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=(42,137,314),required=True)
    parser.add_argument('--arm',choices=('control','candidate'))
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    if args.summarize: summarize(STUDY,args.seed)
    elif args.arm: infer(STUDY,args.seed,args.arm)
    else: parser.error('Choose --arm or --summarize')
