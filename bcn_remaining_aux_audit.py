"""Bounded fitting-only OOF auxiliary-gradient diagnostic, never an optimizer update."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'artifacts/training_error_study_20261104/audit'
OUT = ROOT / 'artifacts/bcn_remaining_20261106/gradient_audit'
DIAGNOSES = ('AK','BCC','BKL','DF','MEL','NV','SCC','VASC')
FEATURES = ('age_scaled','age_missing','sex_female','sex_male','sex_unknown','site_head_neck','site_torso','site_upper_extremity','site_lower_extremity','site_acral','site_genital','site_unknown')

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,obj):
    encoded=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if path.exists() and path.read_text(encoding='utf-8')!=encoded:raise ValueError(f'Preserving existing {path}')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(encoded,encoding='utf-8')
def local(path):
    value=str(path).replace('\\','/')
    if value.startswith('/mnt/') and ROOT.drive:
        return Path(value[5].upper()+':/'+value[7:])
    if len(value)>2 and value[1]==':' and not ROOT.drive:
        return Path('/mnt/'+value[0].lower()+'/'+value[3:])
    return Path(value)
def order(*parts):return hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()

def gradient_stats(a,b):
    import numpy as np
    a=np.asarray(a,dtype=np.float64).reshape(-1);b=np.asarray(b,dtype=np.float64).reshape(-1)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite gradient')
    aa=float(a@a);bb=float(b@b);dot=float(a@b)
    if aa<=1e-24 or bb<=1e-24:return {'valid':False,'binary_norm':math.sqrt(aa),'weighted_aux_norm':math.sqrt(bb),'cosine':None,'q':None,'conflict':None,'reversal':None}
    return {'valid':True,'binary_norm':math.sqrt(aa),'weighted_aux_norm':math.sqrt(bb),'cosine':dot/math.sqrt(aa*bb),'q':dot/aa,'conflict':dot<0,'reversal':dot < -aa}

def selected_sample(audit,images):
    chosen=[];support=[]
    image_groups={}
    for item in images:image_groups.setdefault((item['source'],item['lesion_id']),[]).append(item)
    for fold in (0,1):
        for diagnosis in DIAGNOSES:
            for stratum in (['MEL'] if diagnosis=='MEL' else ['FP','TN']):
                candidates=[r for r in audit if r['source']=='BCN20000' and int(r['oof_fold'])==fold and r['diagnosis']==diagnosis and (stratum=='MEL' or (r['false_positive'].lower()=='true')==(stratum=='FP'))]
                candidates.sort(key=lambda r:order(20261106,fold,diagnosis,stratum,r['lesion_id']))
                selected=candidates[:32 if stratum=='MEL' else 8]
                support.append({'fold':fold,'diagnosis':diagnosis,'stratum':stratum,'available_lesions':len(candidates),'selected_lesions':len(selected)})
                for lesion in selected:
                    image=min(image_groups[(lesion['source'],lesion['lesion_id'])],key=lambda r:order(r['sha256'],r['image_id']))
                    assert int(image['oof_fold'])==fold
                    chosen.append({**{k:image[k] for k in ('source','image_id','lesion_id','split_group_id','target','diagnosis','diagnosis_label_available','sha256','image_path','oof_fold')},'stratum':stratum,'lesion_direct_probability':lesion['direct_probability'],'lesion_audit_threshold':lesion['audit_threshold']})
    return chosen,support

def prepare():
    if (OUT/'audit_plan.json').exists():raise ValueError('Audit already prepared; immutable plan exists.')
    bindings={}
    def bind(path):bindings[str(path.relative_to(ROOT)).replace('\\','/')]=sha(path)
    marker=read(OLD/'audit_complete.json');assert marker['status']=='complete'
    for name in ('fit_manifest.csv','oof_evidence.json','oof_image_predictions.csv'):
        assert sha(OLD/name)==marker['input_sha256'][name];bind(OLD/name)
    assert sha(OLD/'audited_lesions.csv')==marker['outputs_sha256']['audited_lesions.csv']
    for name in ('audited_lesions.csv','audit_complete.json'):bind(OLD/name)
    fit=rows(OLD/'fit_manifest.csv');lookup={(r['source'],r['image_id']):r for r in fit}
    sample,support=selected_sample(rows(OLD/'audited_lesions.csv'),rows(OLD/'oof_image_predictions.csv'))
    assert 0<len(sample)<=288 and len({r['lesion_id'] for r in sample})==len(sample)
    checkpoints=[]
    for evidence in read(OLD/'oof_evidence.json')['folds']:
        fold=evidence['fold'];directory=OLD/f'fold_{fold}'
        train=rows(directory/'train_manifest.csv');selection=rows(directory/'selection_manifest.csv');oof=rows(directory/'oof_manifest.csv')
        for a,b in ((train,selection),(train,oof),(selection,oof)):
            for column in ('split_group_id','lesion_id','image_id','sha256'):
                assert not set(r[column] for r in a)&set(r[column] for r in b)
        allowed={(r['source'],r['image_id']):r for r in oof}
        for row in [r for r in sample if int(r['oof_fold'])==fold]:
            original=lookup[(row['source'],row['image_id'])];heldout=allowed[(row['source'],row['image_id'])]
            assert original['study_role']=='fit' and int(original['original_fold']) in (2,3,4)
            assert heldout['audit_role']=='oof' and heldout['study_role']=='fit'
            for field in ('source','image_id','lesion_id','split_group_id','target','diagnosis','sha256'):
                assert row[field]==original[field]==heldout[field]
            assert row['diagnosis_label_available']=='1' and int(row['target'])==int(row['diagnosis']=='MEL')
            assert sha(local(row['image_path']))==row['sha256']
        checkpoint=local(evidence['checkpoint_path']);assert sha(checkpoint)==evidence['checkpoint_sha256'];bind(checkpoint)
        config=read(checkpoint.parent/'run_config.json');schema=read(checkpoint.parent/'metadata_schema.json')
        assert config['diagnosis_loss_weight']==.25 and config['risk_loss']=='bce' and config['label_smoothing']==0
        assert config['training_metadata_policy']=='unknown' and config['risk_features']=='image_only' and config['image_size']==300
        assert tuple(schema['feature_names'])==FEATURES and schema['age_median']==55
        for path in (checkpoint.parent/'run_config.json',checkpoint.parent/'metadata_schema.json',directory/'train_manifest.csv',directory/'selection_manifest.csv',directory/'oof_manifest.csv'):bind(path)
        checkpoints.append({'fold':fold,'path':str(checkpoint.relative_to(ROOT)).replace('\\','/'),'sha256':sha(checkpoint)})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'sample.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(sample[0]));writer.writeheader();writer.writerows(sample)
    plan={'prepared_at':now(),'training_only':True,'new_training':False,'no_outer_data':True,'hypothesis':'Auxiliary diagnosis supervision may oppose binary melanoma discrimination at shared features; direct first-order diagnostic before any loss ablation.',
        'sampling':'Each fold/negative diagnosis/lesion-OOF-FP-or-TN: first8 deterministic SHA256-ranked lesions;32MEL. One image selected independently of its score by SHA256 rank. Original fitting held-out-group OOF models only.',
        'sample_count':len(sample),'sample_sha256':sha(OUT/'sample.csv'),'stratum_support':support,'checkpoints':checkpoints,'input_sha256':bindings,'audit_code_sha256':sha(Path(__file__)),
        'diagnostic':'Inference mode, original300px decoding/resize and unknown metadata. Native BCE and CE(label smoothing0). gB=dBCE/dshared;gA=.25*dCE/dshared;cosine and q=dot(gB,gA)/norm(gB)^2;conflict q<0;first-order combined reversal q<−1. Also projection kernel+bias gradients per image and fixed groups8.',
        'fixed_batch_rule':'Within each fold retain sample order, aggregate consecutive8 gradients;last smaller batch retained. These enriched diagnostic batches do not reproduce production sampler.',
        'relevance_gate':'Auxiliary ablation is supported only if both folds show negative mean q on BCN negative-FP shared-feature gradients and negative cosine for a majority of those FP samples; report parameter-gradient agreement and magnitude, not only sign. No threshold search or parameter fit.',
        'limits':['Inference-mode local proxy omits dropout, augmentation, AdamW state, backbone-wide gradients, gradient clipping and real training batches.','FP/TN-stratified diagnosis-capped sample is enriched and cannot estimate population interference prevalence.','One image per recorded lesion may not itself meet the lesion-level FP rule.','Missing patient IDs preclude complete patient independence.','This diagnostic alone cannot prove training-time causality.'],
        'estimated_gpu_minutes':'3–8','stopping_rule':'One fixed diagnostic,≤288images;no additional search or model updates.'}
    write(OUT/'audit_plan.json',plan);print(json.dumps({'prepared':len(sample),'plan_sha256':sha(OUT/'audit_plan.json'),'support':support},indent=2))

def run():
    started=time.monotonic();plan=read(OUT/'audit_plan.json')
    assert sha(Path(__file__))==plan['audit_code_sha256'] and sha(OUT/'sample.csv')==plan['sample_sha256']
    for name,value in plan['input_sha256'].items():assert sha(ROOT/name)==value,name
    if (OUT/'gradient_results.json').exists():raise ValueError('Preserving completed audit')
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2);tf.config.threading.set_intra_op_parallelism_threads(2)
    gpus=tf.config.list_physical_devices('GPU');assert gpus,'GPU required for bounded diagnostic'
    for gpu in gpus:tf.config.experimental.set_memory_growth(gpu,True)
    sample=rows(OUT/'sample.csv');results=[];batches=[]
    for checkpoint in plan['checkpoints']:
        fold=checkpoint['fold'];model=tf.keras.models.load_model(ROOT/checkpoint['path'],compile=False)
        projection=model.get_layer('image_projection')
        diagnostic=tf.keras.Model(model.inputs,{'features':projection.output,'binary':model.get_layer('high_risk').output,'diagnosis':model.get_layer('diagnosis').output})
        binary_loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.)
        diagnosis_loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.)
        subset=[r for r in sample if int(r['oof_fold'])==fold];sum_b=None;sum_a=None;batch_ids=[]
        for i,row in enumerate(subset):
            path=local(row['image_path']);assert sha(path)==row['sha256']
            image=tf.io.decode_jpeg(tf.io.read_file(str(path)),channels=3)
            image=tf.image.resize(image,[300,300],antialias=True)/255.
            meta=tf.constant([[.55,1.,0.,0.,1.,0.,0.,0.,0.,0.,0.,1.]],tf.float32)
            with tf.GradientTape(persistent=True) as tape:
                values=diagnostic({'image':image[None],'metadata':meta},training=False)
                lb=binary_loss(tf.constant([[float(row['target'])]]),values['binary'])
                ld=diagnosis_loss(tf.one_hot([DIAGNOSES.index(row['diagnosis'])],8),values['diagnosis'])
            tensors=[values['features'],projection.kernel,projection.bias]
            gb=tape.gradient(lb,tensors);gd=tape.gradient(ld,tensors);del tape
            assert all(v is not None for v in gb+gd)
            b=[v.numpy().astype('float64').reshape(-1) for v in gb];a=[.25*v.numpy().astype('float64').reshape(-1) for v in gd]
            pb=np.concatenate(b[1:]);pa=np.concatenate(a[1:]);fg=gradient_stats(b[0],a[0]);pg=gradient_stats(pb,pa)
            result={k:row[k] for k in ('source','image_id','lesion_id','diagnosis','target','stratum')};result.update({'fold':fold,'binary_probability':float(values['binary'].numpy()[0,0]),'melanoma_aux_probability':float(values['diagnosis'].numpy()[0,4]),'binary_loss':float(lb.numpy()),'aux_loss_unweighted':float(ld.numpy()),'feature':fg,'projection_parameters':pg})
            results.append(result);sum_b=pb.copy() if sum_b is None else sum_b+pb;sum_a=pa.copy() if sum_a is None else sum_a+pa;batch_ids.append(row['image_id'])
            if len(batch_ids)==8 or i==len(subset)-1:
                batches.append({'fold':fold,'image_ids':batch_ids,'count':len(batch_ids),'projection_parameters':gradient_stats(sum_b/len(batch_ids),sum_a/len(batch_ids))});sum_a=sum_b=None;batch_ids=[]
            if (i+1)%16==0:print(f'fold{fold}: {i+1}/{len(subset)}',flush=True)
        del diagnostic,model;tf.keras.backend.clear_session()
    def aggregate(items,key):
        selected=[r[key] for r in items if r[key]['valid']]
        return {'count':len(items),'valid_count':len(selected),'mean_cosine':float(np.mean([r['cosine'] for r in selected])) if selected else None,'median_cosine':float(np.median([r['cosine'] for r in selected])) if selected else None,'mean_q':float(np.mean([r['q'] for r in selected])) if selected else None,'median_q':float(np.median([r['q'] for r in selected])) if selected else None,'conflict_fraction':float(np.mean([r['conflict'] for r in selected])) if selected else None,'reversal_fraction':float(np.mean([r['reversal'] for r in selected])) if selected else None}
    groups=[]
    for fold in (0,1):
        for stratum in ('FP','TN','MEL'):
            for diagnosis in ('ALL',)+DIAGNOSES:
                items=[r for r in results if r['fold']==fold and r['stratum']==stratum and (diagnosis=='ALL' or r['diagnosis']==diagnosis)]
                if items:groups.append({'fold':fold,'stratum':stratum,'diagnosis':diagnosis,'feature':aggregate(items,'feature'),'projection_parameters':aggregate(items,'projection_parameters')})
    fp=[r for r in groups if r['stratum']=='FP' and r['diagnosis']=='ALL']
    supported=len(fp)==2 and all(r['feature']['mean_q']<0 and r['feature']['conflict_fraction']>.5 for r in fp)
    output={'completed_at':now(),'status':'complete','plan_sha256':sha(OUT/'audit_plan.json'),'sample_sha256':sha(OUT/'sample.csv'),'code_sha256':sha(Path(__file__)),'training_only':True,'optimizer_steps':0,'images':len(results),'seconds':time.monotonic()-started,'tensorflow_version':tf.__version__,'auxiliary_ablation_relevance_gate_passed':supported,'groups':groups,'fixed_batches':batches,'per_image':results,'limitations':plan['limits']}
    write(OUT/'gradient_results.json',output);print(json.dumps({'status':'complete','images':len(results),'relevance_gate':supported,'seconds':output['seconds'],'fp_groups':fp},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','run'));args=parser.parse_args()
    prepare() if args.action=='prepare' else run()
