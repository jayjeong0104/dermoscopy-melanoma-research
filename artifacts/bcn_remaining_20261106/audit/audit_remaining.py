"""Exploratory fitting-only BCN audit; no scoring/selection cohort reads."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'artifacts/training_error_study_20261104/audit'
OUT=Path(__file__).parent

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    marker=json.loads((OLD/'audit_complete.json').read_text())
    inputs={}
    def load(name):
        sha=digest(OLD/name)
        expected={**marker['input_sha256'],**marker['outputs_sha256']}[name]
        assert sha==expected,(name,sha,expected)
        inputs[name]=sha
        return pd.read_csv(OLD/name)
    fit=load('fit_manifest.csv'); im=load('oof_image_predictions.csv'); ls=load('oof_predictions.csv'); al=load('audited_lesions.csv')
    assert set(fit.study_role)=={'fit'} and set(im.study_role)=={'audit_oof'} and set(ls.study_role)=={'audit_oof'}
    assert set(im.image_id)==set(fit.image_id)
    assert len(im)==len(fit)
    assert not im.image_id.duplicated().any()
    assert set(zip(im.source,im.lesion_id))==set(zip(ls.source,ls.lesion_id))
    assert set(ls.target)=={0,1} and ((ls.target==1)==(ls.diagnosis=='MEL')).all()
    ls=ls.merge(al[['source','lesion_id','high_border_dark']],on=['source','lesion_id'],validate='one_to_one')
    im=im.merge(ls[['source','lesion_id','audit_threshold','prediction']],on=['source','lesion_id'],validate='many_to_one')
    im['ipred']=im.direct_probability>=im.audit_threshold
    im['logit']=np.log(np.clip(im.direct_probability,1e-6,1-1e-6)/(1-np.clip(im.direct_probability,1e-6,1-1e-6)))
    spread=im.groupby(['source','lesion_id'],sort=True).agg(min_probability=('direct_probability','min'),max_probability=('direct_probability','max'),std_logit=('logit','std'),nviews=('image_id','size'),positive_views=('ipred','sum'),mean_probability=('direct_probability','mean'),median_probability=('direct_probability','median'),mean_logit=('logit','mean')).reset_index()
    spread['logit_mean_probability']=1/(1+np.exp(-spread.mean_logit))
    ls=ls.merge(spread,on=['source','lesion_id'],validate='one_to_one')
    assert np.allclose(ls.direct_probability,ls.logit_mean_probability,atol=1e-6)
    ls['positive_fraction']=ls.positive_views/ls.nviews
    ls['binary_logit']=np.log(np.clip(ls.direct_probability,1e-6,1-1e-6)/(1-np.clip(ls.direct_probability,1e-6,1-1e-6)))
    ls['diagnosis_mel_logit']=np.log(np.clip(ls.diagnosis_probability_MEL,1e-6,1-1e-6)/(1-np.clip(ls.diagnosis_probability_MEL,1e-6,1-1e-6)))
    diagcols=[c for c in ls if c.startswith('diagnosis_probability_')]
    ls['diagnosis_argmax']=ls[diagcols].idxmax(axis=1).str.removeprefix('diagnosis_probability_')
    ls['diagnosis_correct']=ls.diagnosis_argmax==ls.diagnosis
    def desc(g):
        return {'n':len(g),'positive':int(g.target.sum()),'FP':int(((g.target==0)&(g.prediction==1)).sum()),'FN':int(((g.target==1)&(g.prediction==0)).sum()),
            'mean_probability':float(g.direct_probability.mean()),'median_probability':float(g.direct_probability.median()),'mean_diagnosis_mel_probability':float(g.diagnosis_probability_MEL.mean()),'diagnosis_argmax_accuracy':float(g.diagnosis_correct.mean()),
            'mean_views':float(g.nviews.mean()),'median_logit_std_multiview':float(g.loc[g.nviews>1,'std_logit'].median()) if (g.nviews>1).any() else None,
            'multiview':int((g.nviews>1).sum()),'mixed_view_predictions':int(((g.positive_views>0)&(g.positive_views<g.nviews)).sum()),'majority_positive':int((g.positive_fraction>=.5).sum()),'all_views_positive':int((g.positive_fraction==1).sum())}
    diagnosis=[dict(source=s,fold=int(f),diagnosis=d,**desc(g)) for (s,f,d),g in ls.groupby(['source','oof_fold','diagnosis'])]
    subsets=[]
    for (s,f),g in ls.groupby(['source','oof_fold']):
        for label,sub in [('negative_FP',g[(g.target==0)&(g.prediction==1)]),('negative_TN',g[(g.target==0)&(g.prediction==0)]),('positive_TP',g[(g.target==1)&(g.prediction==1)]),('positive_FN',g[(g.target==1)&(g.prediction==0)]),('nonheavy_negative_FP',g[(g.target==0)&(g.prediction==1)&~g.high_border_dark]),('nonheavy_negative_TN',g[(g.target==0)&(g.prediction==0)&~g.high_border_dark])]:
            subsets.append(dict(source=s,fold=int(f),subset=label,**desc(sub)))
    ranking=[]
    # Descriptive AUROC/head agreement only. No optimized blend or threshold search.
    for (s,f),g in ls.groupby(['source','oof_fold']):
        for score in ['direct_probability','diagnosis_probability_MEL']:
            ranking.append({'source':s,'fold':int(f),'score':score,'roc_auc':float(roc_auc_score(g.target,g[score])),'ap':float(average_precision_score(g.target,g[score]))})
    cross=[]
    for (s,f),g in ls.groupby(['source','oof_fold']):
        neg=g[(g.target==0)&(g.prediction==1)]
        cross.append({'source':s,'fold':int(f),'correlation_binary_diagnosis_logits':float(g.binary_logit.corr(g.diagnosis_mel_logit)),
            'FP':len(neg),'FP_aux_argmax_MEL':int((neg.diagnosis_argmax=='MEL').sum()),'FP_aux_correct':int(neg.diagnosis_correct.sum()),
            'FP_aux_MEL_below_same_descriptive_threshold':int((neg.diagnosis_probability_MEL<neg.audit_threshold).sum())})
    bcn=ls[ls.source=='BCN20000']
    hard=bcn[(bcn.target==0)&(bcn.prediction==1)]
    result={'scope':'Original fitting-only OOF reused exploratory audit. No inner-model-selection, calibration, scored, test, HIBA, or external cohort read. OOF model thresholds are fixed historical inner thresholds, not retuned here.',
      'inputs_sha256':inputs,'audit_complete_sha256':digest(OLD/'audit_complete.json'),'code_sha256':digest(Path(__file__)),
      'diagnosis_strata':diagnosis,'error_subsets':subsets,'ranking':ranking,'cross_head':cross,
      'BCN_FP_diagnosis_counts':hard.diagnosis.value_counts().to_dict(),
      'BCN_FP_multiview_summary':desc(hard),
      'BCN_nonheavy_FP_multiview_summary':desc(hard[~hard.high_border_dark]),
      'BCN_FP_by_diagnosis_argmax':pd.crosstab(hard.diagnosis,hard.diagnosis_argmax).to_dict(),
      'BCN_nonheavy_FP_diagnosis_counts':hard[~hard.high_border_dark].diagnosis.value_counts().to_dict(),
      'BCN_label_and_identity_checks':{'melanoma_target_agrees_with_diagnosis':bool(((bcn.target==1)==(bcn.diagnosis=='MEL')).all()),'diagnosis_label_available':bcn.diagnosis_label_available.value_counts().to_dict(),'all_negative_diagnoses_include_other_cancers':True,'missing_patient_ids_images':int(fit.loc[fit.source=='BCN20000','patient_id'].isna().sum()),'patient_independence_proven':False,'width_height_counts':fit.loc[fit.source=='BCN20000'].groupby(['width','height']).size().rename('n').reset_index().to_dict('records')},
      'limitations':['Head score agreement does not measure gradient compatibility.','Same-lesion photos share identities but differ in view, magnification and acquisition; score spread is not causal augmentation evidence.','No label adjudication or clinical lesion segmentation.','OOF models are lower-budget diagnostics, not the latest development checkpoint.']}
    (OUT/'remaining_oof_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    ls.to_csv(OUT/'remaining_oof_lesions.csv',index=False)
    print(json.dumps({k:result[k] for k in ['BCN_FP_diagnosis_counts','BCN_nonheavy_FP_diagnosis_counts','BCN_FP_multiview_summary','cross_head','ranking']},indent=2))

if __name__=='__main__':main()
