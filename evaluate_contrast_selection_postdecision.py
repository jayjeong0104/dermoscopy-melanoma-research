"""Fixed-threshold inner reporting after the contrast study's immutable decision.

No fitting, threshold selection, or scored/protected image access. Both pilot
strengths are reported, including the losing strength. The pilot control reuses
the exact independently checked fit-regime selection cache without inference.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import evaluate_siim_diversity_gpu as gpu
import fit_regime_audit as fit_audit
from evaluate_milk_selection_postdecision import validate_selection, load_selection, validate_config
from contrast_storage import ScopedStorage, canonical_relative
from foundation_common import ROOT, fingerprint, save_json, save_chunk, read_chunk
from artifact_io import save_csv
from compare_model_runs import file_hash
from development_evaluation import confusion_metrics

STUDY=ROOT/'artifacts/contrast_correction_20261108'
ORIGIN=ROOT/'artifacts/training_error_study_20261104'
SEEDS=(42,137,314)
PILOT_ARMS=('control','candidate_018','candidate_010')
TF_VERSION,KERAS_VERSION='2.21.0','3.15.1'
BOOTSTRAPS=2000
CODE=tuple(dict.fromkeys((*gpu.CODE,*fit_audit.CODE,'evaluate_milk_selection_postdecision.py',
    'evaluate_contrast_selection_postdecision.py','test_evaluate_contrast_selection_postdecision.py',
    'contrast_storage.py','train_contrast_correction.py','development_evaluation.py')))


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def arms_for(seed):
    if seed not in SEEDS:raise ValueError('Unplanned seed')
    return PILOT_ARMS if seed==42 else ('control','candidate')
def bind(path):return {str(Path(path).relative_to(ROOT).as_posix()):file_hash(path)}
def immutable_json(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError('Preserving differing completed reporting artifact: '+str(path))
    else:save_json(path,value)


def check_marker(path):
    """Verify marker-relative metadata outputs without accepting path escapes."""
    record=read(path);outputs=record.get('outputs_sha256')
    if not isinstance(outputs,dict) or not outputs:raise ValueError('Missing completion output bindings')
    bindings=bind(path)
    for name,expected in outputs.items():
        canonical_relative(name);child=(path.parent/name).resolve()
        if not child.is_relative_to(path.parent.resolve()) or file_hash(child)!=expected:
            raise ValueError('Completed evidence changed or escaped its marker: '+name)
        bindings.update(bind(child))
    return record,bindings


def guard(study,seed):
    study=Path(study).resolve()
    if study!=STUDY.resolve() or seed not in SEEDS:raise ValueError('Only the fixed contrast study is eligible')
    complete,bindings=check_marker(study/'study_complete.json')
    result=read(study/'study_result.json');plan=read(study/'experiment_plan.json')
    if complete.get('status')!='complete' or seed not in result.get('completed_seeds',[]):
        raise ValueError('Postdecision reporting requires completed study decision')
    for name in ('study_result.json','experiment_plan.json'):
        if complete['outputs_sha256'].get(name)!=file_hash(study/name):raise ValueError('Decision/plan not frozen by completion')
    if result.get('independent_confirmation') is not False or result.get('automatic_promotion') is not False:
        raise ValueError('Unexpected confirmation/promotion claim')
    _,pair_bindings=check_marker(study/f'seed_{seed}/pair_complete.json');bindings.update(pair_bindings)
    report=read(study/f'seed_{seed}/report.json')
    if report['plan_fingerprint']!=fingerprint(plan):raise ValueError('Pair differs from frozen plan')
    for name in CODE:
        if plan['code_sha256'].get(name)!=file_hash(ROOT/name):raise ValueError('Unfrozen postdecision source: '+name)
    return bindings


def arm_record(study,seed,arm):
    if arm not in arms_for(seed):raise ValueError('Unplanned arm')
    storage=ScopedStorage();directory=study/f'seed_{seed}'/arm
    if seed==42 and arm=='control':
        external=read(directory/'external_control.json');original=ORIGIN/'seed_42/control'
        if storage.resolve(external['origin_control_directory'])!=original.resolve():raise ValueError('Unexpected cached control origin')
        for name,expected in external['files_sha256'].items():
            canonical_relative(name)
            if file_hash(ROOT/name)!=expected:raise ValueError('Reused control evidence changed')
        _,_=check_marker(original/'training_complete.json')
        selection=read(original/'selection.json');run=storage.resolve(read(original/'training_complete.json')['run_dir'])
    else:
        record_path=directory/'external_training_record.json'
        if not record_path.exists():
            treatment=read(directory/'selected_treatment.json')
            actual=treatment['arm']
            if actual not in ('candidate_018','candidate_010'):raise ValueError('Unplanned candidate alias')
            record_path=study/f'seed_{seed}'/actual/'external_training_record.json'
        record=read(record_path);storage.verify_training_record(record)
        if record['seed']!=seed:raise ValueError('Cross-seed external training record')
        run=storage.resolve(record['run_directory'],must_exist=True);selection=read(directory/'selection.json')
    if selection.get('calibration_or_scoring_used') is not False:raise ValueError('Checkpoint selection used outer outcomes')
    selected=selection['selected'];model=storage.resolve(selected['checkpoint'],must_exist=True)
    if model.parent!=run or file_hash(model)!=selected['sha256']:raise ValueError('Selected checkpoint changed')
    history=pd.read_csv(run/'training_history.csv')
    matches=history[history.stage.eq(selected['stage']) & (history.epoch+1).eq(selected['epoch_one_based'])]
    if len(matches)!=1:raise ValueError('Selected history epoch ambiguous')
    row=matches.iloc[0];threshold=float(row.val_lesion_threshold)
    if not np.isfinite(threshold) or not 0<=threshold<=1 or not np.isclose(float(row.val_lesion_specificity),selected['score'],atol=1e-12,rtol=0):
        raise ValueError('Logged threshold/selection score invalid')
    config=read(run/'run_config.json');validate_config(config)
    if seed==42 and arm=='control' and selected['sha256']!=fit_audit.MODEL_SHA:raise ValueError('Wrong control cache checkpoint')
    if arm!='control':
        expected=.18 if arm=='candidate_018' else .10 if arm=='candidate_010' else read(study/f'seed_{seed}/report.json')['contrast_strength']
        if config.get('contrast_strength')!=expected:raise ValueError('Candidate treatment differs from arm')
    return model,run,selected,threshold,config


def validate_cached_plan(plan,bindings,selected,manifest_sha,threshold,run_config_sha,metadata_sha):
    expected=dict(decision_input_sha256=bindings,model_sha256=selected['sha256'],selected=selected,
        manifest_sha256=manifest_sha,logged_selection_threshold=threshold,run_config_sha256=run_config_sha,
        metadata_schema_sha256=metadata_sha,threshold_refitted=False,decision_feedback=False,study_role='model_selection',
        batch_size=4,image_size=300,views=1,tensorflow_version=TF_VERSION,keras_version=KERAS_VERSION)
    if any(plan.get(key)!=value for key,value in expected.items()):raise ValueError('Cached reporting inputs/model/recipe changed')


def verify_completed(output,plan):
    marker=read(output/'inference_complete.json')
    required={'inference_plan.json','predictions.csv','image_predictions.csv',*[f'code_snapshot/{n}' for n in CODE]}
    if plan.get('reused_fit_regime_control_cache'):required.add('reused_cache.json')
    else:required.update(f'images_{start:06d}.npz' for start in range(0,plan['images'],gpu.CHUNK_IMAGES))
    if marker.get('status')!='complete' or marker.get('plan_fingerprint')!=fingerprint(plan) or not required<=set(marker.get('outputs_sha256',{})):
        raise ValueError('Reporting cache is not complete/bound')
    check_marker(output/'inference_complete.json')
    return marker


def verify_reusable_control_cache(frame,selected,threshold):
    fit_audit.verify_preparation();fit_audit.verify_inference('selection')
    if selected['sha256']!=fit_audit.MODEL_SHA or threshold!=fit_audit.THRESHOLD:raise ValueError('Control cache model/threshold mismatch')
    source=fit_audit.OUTPUT/'selection';cached=pd.read_csv(source/'image_predictions.csv',low_memory=False)
    required=gpu.IDENTITY
    left=cached[required].astype(str).sort_values(['source','image_id']).reset_index(drop=True)
    right=frame[required].astype(str).sort_values(['source','image_id']).reset_index(drop=True)
    if not left.equals(right):raise ValueError('Control prediction cache does not match full selection identities')
    marker=read(source/'inference_complete.json')
    return source,dict(kind='exact_preexisting_fit_regime_selection_cache',model_sha256=selected['sha256'],
        inference_complete_sha256=file_hash(source/'inference_complete.json'),source_directory=str(source),
        files_sha256={name:marker['outputs_sha256'][name] for name in ('predictions.csv','image_predictions.csv')},new_inference=False)


def infer(study,seed,arm):
    bindings=guard(study,seed);manifest,frame=load_selection(study)
    model_path,run,selected,threshold,config=arm_record(study,seed,arm)
    reuse=seed==42 and arm=='control';output=study/f'postdecision_selection/seed_{seed}/{arm}';output.mkdir(parents=True,exist_ok=True)
    plan=dict(version=1,scope='postdecision_inner_selection_only',decision_input_sha256=bindings,
        model_sha256=selected['sha256'],selected=selected,run_config_sha256=file_hash(run/'run_config.json'),
        metadata_schema_sha256=file_hash(run/'metadata_schema.json'),manifest_sha256=file_hash(manifest),
        study_role='model_selection',images=len(frame),seed=seed,arm=arm,batch_size=4,image_size=300,views=1,
        metadata='unknown using saved median',direct_aggregation='sigmoid_mean_clipped_logit',clip=1e-6,
        diagnosis_aggregation='arithmetic_mean',chunk_images=gpu.CHUNK_IMAGES,tensorflow_version=TF_VERSION,
        keras_version=KERAS_VERSION,mixed_precision_policy='mixed_float16',logged_selection_threshold=threshold,
        threshold_refitted=False,decision_feedback=False,reused_fit_regime_control_cache=reuse,
        code_sha256={n:file_hash(ROOT/n) for n in CODE},calibration_scored_test_hiba_access=False)
    if (output/'inference_plan.json').exists() and read(output/'inference_plan.json')!=plan:raise ValueError('Different existing diagnostic plan')
    if (output/'inference_complete.json').exists():
        if reuse:verify_reusable_control_cache(frame,selected,threshold)
        return verify_completed(output,plan)
    immutable_json(output/'inference_plan.json',plan);(output/'code_snapshot').mkdir(exist_ok=True)
    for name,expected in plan['code_sha256'].items():
        destination=output/'code_snapshot'/name
        if destination.exists() and file_hash(destination)!=expected:raise ValueError('Changed reporting source snapshot')
        if not destination.exists():shutil.copyfile(ROOT/name,destination)
    names=['inference_plan.json','predictions.csv','image_predictions.csv',*[f'code_snapshot/{n}' for n in CODE]]
    if reuse:
        source,evidence=verify_reusable_control_cache(frame,selected,threshold)
        for name in ('predictions.csv','image_predictions.csv'):
            target=output/name
            if target.exists() and file_hash(target)!=evidence['files_sha256'][name]:raise ValueError('Changed reused prediction copy')
            if not target.exists():shutil.copyfile(source/name,target)
        immutable_json(output/'reused_cache.json',evidence);names.append('reused_cache.json')
    else:
        import tensorflow as tf
        import keras
        import train_multitask as training
        if tf.__version__!=TF_VERSION or keras.__version__!=KERAS_VERSION:raise ValueError('Pinned runtime required')
        runtime=training.configure_runtime('on')
        if not tf.config.list_physical_devices('GPU') or runtime['mixed_precision_policy']!='mixed_float16':raise RuntimeError('Pinned GPU inference required')
        training.set_random_seeds(seed);tf.config.experimental.enable_op_determinism()
        encoder=gpu.unknown_metadata_encoder(read(run/'metadata_schema.json'),training.MetadataEncoder)
        model=tf.keras.models.load_model(model_path,compile=False)
        if arm!='control':
            from train_contrast_correction import assert_corrected_model
            assert_corrected_model(model,config['contrast_strength'])
        chunks=[]
        for start in range(0,len(frame),gpu.CHUNK_IMAGES):
            part=frame.iloc[start:start+gpu.CHUNK_IMAGES];path=output/f'images_{start:06d}.npz';key=gpu.chunk_key(plan,start,part)
            gpu.verify_image_bytes(part)
            if path.exists():values=read_chunk(path,key,len(part),9)
            else:
                dataset=training.build_dataset(gpu.prepare_training_frame(part),encoder,image_size=300,batch_size=4,
                    training=False,data_workers=2,seed=seed,prefetch_batches=1,mask_metadata=True)
                direct,diagnosis=training.unpack_predictions(model,model.predict(dataset,verbose=0))
                values=gpu.validate_probabilities(np.column_stack((direct,diagnosis)),len(part));gpu.verify_image_bytes(part);save_chunk(path,values,key)
            chunks.append(values);names.append(path.name);print(f'{seed}/{arm} inner reporting: {start+len(part)}/{len(frame)}',flush=True)
        values=np.concatenate(chunks);save_csv(gpu.lesion_predictions(frame,values,training.aggregate_predictions_by_lesion),output/'predictions.csv')
        images=frame[gpu.IDENTITY+['study_role']].copy();images['direct_probability']=values[:,0];save_csv(images,output/'image_predictions.csv')
    if guard(study,seed)!=bindings or file_hash(model_path)!=selected['sha256']:raise ValueError('Frozen decision/model changed during reporting')
    immutable_json(output/'inference_complete.json',dict(status='complete',completed_at=gpu.now(),plan_fingerprint=fingerprint(plan),
        decision_feedback=False,study_role='model_selection',new_inference=not reuse,outputs_sha256={name:file_hash(output/name) for name in names}))
    return verify_completed(output,plan)


def describe_slices(data,thresholds,repetitions=BOOTSTRAPS,seed=20261108):
    """Same recorded-group draws for all models; all thresholds stay fixed."""
    if 'control' not in thresholds or set(thresholds)-{'control','candidate_018','candidate_010','candidate'}:
        raise ValueError('Unplanned reporting arms')
    result={};rng=np.random.default_rng(seed)
    for label,part in [('ALL',data),*list(data.groupby('source',sort=True))]:
        points={arm:confusion_metrics(part.target,part[arm].ge(threshold),part[arm]) for arm,threshold in thresholds.items()}
        strata=[[group.index.to_numpy() for _,group in source.groupby('split_group_id',sort=True)] for _,source in part.groupby('source',sort=True)]
        differences={arm:{key:[] for key in ('sensitivity','specificity','precision','accuracy','balanced_accuracy','false_positive_reduction_fraction')} for arm in thresholds if arm!='control'}
        for _ in range(repetitions):
            draw=np.concatenate([np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]) for groups in strata])
            sample=part.loc[draw];truth=sample.target.to_numpy(int)
            if len(np.unique(truth))<2:continue
            values={}
            for arm,threshold in thresholds.items():
                call=sample[arm].to_numpy()>=threshold;positive=truth==1;negative=~positive
                tp=int((call&positive).sum());fp=int((call&negative).sum());sens=float(call[positive].mean());spec=float((~call[negative]).mean())
                values[arm]=dict(sensitivity=sens,specificity=spec,precision=tp/(tp+fp) if tp+fp else 0.,
                    accuracy=float((call==truth).mean()),balanced_accuracy=(sens+spec)/2,false_positives=fp)
            for arm,metrics in differences.items():
                for key,entries in metrics.items():
                    if key=='false_positive_reduction_fraction':
                        if values['control']['false_positives']:entries.append(1-values[arm]['false_positives']/values['control']['false_positives'])
                    else:entries.append(values[arm][key]-values['control'][key])
        intervals={arm:{key:dict(lower_95=float(np.quantile(vals,.025)) if vals else None,
            upper_95=float(np.quantile(vals,.975)) if vals else None,valid_replicates=len(vals)) for key,vals in values.items()} for arm,values in differences.items()}
        result[label]=dict(metrics=points,paired_difference_intervals=intervals)
    return result


def summarize(study,seed):
    bindings=guard(study,seed);manifest,frame=load_selection(study);parts=[];thresholds={};inference_bindings={};keep=['source','lesion_id','split_group_id','target']
    for arm in arms_for(seed):
        output=study/f'postdecision_selection/seed_{seed}/{arm}';plan=read(output/'inference_plan.json');verify_completed(output,plan)
        _,run,selected,threshold,_=arm_record(study,seed,arm)
        validate_cached_plan(plan,bindings,selected,file_hash(manifest),threshold,file_hash(run/'run_config.json'),file_hash(run/'metadata_schema.json'))
        if seed==42 and arm=='control':verify_reusable_control_cache(frame,selected,threshold)
        thresholds[arm]=threshold;predictions=pd.read_csv(output/'predictions.csv')
        if not predictions.study_role.eq('model_selection').all():raise ValueError('Nonselection predictions')
        parts.append(predictions[keep+['direct_probability']].rename(columns={'direct_probability':arm}))
        inference_bindings.update(bind(output/'inference_complete.json'))
    data=parts[0]
    for other in parts[1:]:
        data=data.merge(other,on=keep,validate='one_to_one',how='outer',indicator=True)
        if not data._merge.eq('both').all():raise ValueError('Inner-reporting arms do not align')
        data=data.drop(columns='_merge')
    report=dict(seed=seed,scope='selection-biased descriptive reporting only',decision_feedback=False,
        thresholds=thresholds,thresholds_from_selected_epoch_logs=True,thresholds_refitted=False,
        bootstrap=dict(requested_replicates=BOOTSTRAPS,seed=20261108,unit='known recorded group',source_stratified=True,
            interpretation='Paired descriptive intervals conditional on selected models and logged inner thresholds; no checkpoint/operating-point selection or training variation.'),
        slices=describe_slices(data,thresholds),decision_input_sha256=bindings,inference_complete_sha256=inference_bindings)
    output=study/f'postdecision_selection/seed_{seed}';immutable_json(output/'descriptive_report.json',report)
    if (output/'paired_predictions.csv').exists():
        previous=pd.read_csv(output/'paired_predictions.csv')
        try:pd.testing.assert_frame_equal(previous,data,check_exact=False,rtol=0,atol=1e-15)
        except AssertionError as error:raise ValueError('Preserving differing paired reporting predictions') from error
    else:save_csv(data,output/'paired_predictions.csv')
    immutable_json(output/'diagnostics_complete.json',dict(status='complete',decision_feedback=False,thresholds_refitted=False,
        outputs_sha256={name:file_hash(output/name) for name in ('descriptive_report.json','paired_predictions.csv')}))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seed',type=int,choices=SEEDS,required=True)
    parser.add_argument('--arm',choices=(*PILOT_ARMS,'candidate'));parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
    if args.summarize and not args.arm:summarize(STUDY,args.seed)
    elif args.arm and not args.summarize:infer(STUDY,args.seed,args.arm)
    else:parser.error('Choose exactly one --arm or --summarize')
