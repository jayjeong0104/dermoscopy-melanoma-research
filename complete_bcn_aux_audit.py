"""Bind and independently check completed diagnostic summaries; never updates models."""
import math
import statistics
from bcn_remaining_aux_audit import ROOT, OUT, read, rows, sha, write, now


def main():
    plan=read(OUT/'audit_plan.json');result=read(OUT/'gradient_results.json');sample=rows(OUT/'sample.csv')
    assert result['status']=='complete' and result['training_only'] and result['optimizer_steps']==0
    assert result['plan_sha256']==sha(OUT/'audit_plan.json') and result['sample_sha256']==sha(OUT/'sample.csv')
    assert result['code_sha256']==plan['audit_code_sha256']==sha(ROOT/'bcn_remaining_aux_audit.py')
    for path,digest in plan['input_sha256'].items():assert sha(ROOT/path)==digest,path
    assert len(sample)==plan['sample_count']==len(result['per_image'])==result['images']
    checks=0
    for expected,observed in zip(sample,result['per_image']):
        for key in ('source','image_id','lesion_id','diagnosis','target','stratum'):assert expected[key]==observed[key];checks+=1
        assert int(expected['oof_fold'])==observed['fold'];checks+=1
        for key in ('feature','projection_parameters'):
            value=observed[key]
            if value['valid']:
                assert math.isclose(value['q'],value['cosine']*value['weighted_aux_norm']/value['binary_norm'],rel_tol=1e-10,abs_tol=1e-12)
                assert value['conflict']==(value['q']<0) and value['reversal']==(value['q'] < -1)
                checks+=3
    for group in result['groups']:
        items=[r for r in result['per_image'] if r['fold']==group['fold'] and r['stratum']==group['stratum'] and (group['diagnosis']=='ALL' or r['diagnosis']==group['diagnosis'])]
        for key in ('feature','projection_parameters'):
            valid=[r[key] for r in items if r[key]['valid']];reported=group[key]
            assert reported['count']==len(items) and reported['valid_count']==len(valid);checks+=2
            for field,expected in {
                'mean_cosine':statistics.mean(r['cosine'] for r in valid),
                'median_cosine':statistics.median(r['cosine'] for r in valid),
                'mean_q':statistics.mean(r['q'] for r in valid),
                'median_q':statistics.median(r['q'] for r in valid),
                'conflict_fraction':statistics.mean(r['conflict'] for r in valid),
                'reversal_fraction':statistics.mean(r['reversal'] for r in valid),
            }.items():assert math.isclose(reported[field],expected,rel_tol=1e-10,abs_tol=1e-12);checks+=1
    groups=[g for g in result['groups'] if g['stratum']=='FP' and g['diagnosis']=='ALL']
    gate=len(groups)==2 and all(g['feature']['mean_q']<0 and g['feature']['conflict_fraction']>.5 for g in groups)
    assert gate==result['auxiliary_ablation_relevance_gate_passed'];checks+=1
    marker={'status':'complete','completed_at_utc':now(),'training_only':True,'scored_or_calibration_data_used':False,'optimizer_steps':0,
        'auxiliary_ablation_relevance_gate_passed':gate,'independent_arithmetic_checks':checks,
        'inputs_sha256':plan['input_sha256'],
        'outputs_sha256':{name:sha(OUT/name) for name in ('audit_plan.json','sample.csv','gradient_results.json')},
        'code_sha256':{name:sha(ROOT/name) for name in ('bcn_remaining_aux_audit.py','test_bcn_remaining_aux_audit.py','complete_bcn_aux_audit.py')},
        'limit':'Saved gradient arithmetic and identity/group summaries checked; original TensorFlow backpropagation not rerun. No clinical or optimizer-wide causal claim.'}
    write(OUT/'audit_complete.json',marker)
    print({'status':'complete','checks':checks,'relevance_gate':gate,'marker_sha256':sha(OUT/'audit_complete.json')})


if __name__=='__main__':main()
