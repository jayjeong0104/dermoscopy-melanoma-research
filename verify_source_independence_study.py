"""Independent saved-artifact verification of factorized source/class sampling.

Reuses the previous independent verifier, never the experiment's sampler or
evaluator. No original image access, model inference, or bootstrap rerun.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, PINS, META, read, local,
    object_sha, recompute_allocation, expected_mass_summary, quota)

DEFAULT=ROOT/"artifacts/source_independence_20261106"


def recompute_independence(fitting):
    """Derive q(s)=P_control(s) and replace P(s|class) by q(s) in both classes."""
    frame,counts,previous,previous_p=recompute_allocation(fitting)
    control=previous["control"]
    sources=sorted(set(control["0"])|set(control["1"]))
    if set(control["0"])!=set(control["1"]):
        raise ValueError("Every source needs fitting examples of both binary classes.")
    marginal={source:.75*control["0"][source]+.25*control["1"][source] for source in sources}
    candidate={"0":dict(marginal),"1":dict(marginal)}
    probability=np.zeros(len(frame),dtype=float)
    for (source,target),rows in frame.groupby(["source","target"]):
        patients=rows.patient_unit.nunique()
        lesions=rows.groupby("patient_unit").lesion_id.transform("nunique").to_numpy()
        photos=rows.groupby(["patient_unit","lesion_id"]).image_id.transform("size").to_numpy()
        probability[rows.index]=(.25 if target else .75)*marginal[source]/patients/lesions/photos
    return frame,counts,{"control":control,"candidate":candidate},{"control":previous_p["control"],"candidate":probability}


def joint_statistics(weights):
    sources=sorted(set(weights["0"])|set(weights["1"]))
    negative=np.asarray([.75*weights["0"].get(source,0.) for source in sources])
    melanoma=np.asarray([.25*weights["1"].get(source,0.) for source in sources])
    marginal=negative+melanoma
    if not np.isfinite(marginal).all() or (marginal<=0).any() or not math.isclose(float(marginal.sum()),1.,abs_tol=1e-12):
        raise ValueError("Invalid source/class probability distribution.")
    conditional=melanoma/marginal
    joint=np.stack((negative,melanoma),axis=1)
    independent=marginal[:,None]*np.array([.75,.25])[None,:]
    present=joint>0
    information=float(np.sum(joint[present]*np.log2(joint[present]/independent[present])))
    return {"source_marginal":dict(zip(sources,map(float,marginal))),
        "melanoma_fraction_given_source":dict(zip(sources,map(float,conditional))),
        "mutual_information_bits":information}


def source_only_statistics(rows):
    """Weighted pair-count AUC and threshold-block AP, without sklearn's evaluator."""
    sources=sorted({row["source"] for row in rows});records=[]
    if len(rows)!=2*len(sources): raise ValueError("Source/class counts must be unique.")
    for source in sources:
        counts=[]
        for target in (0,1):
            selected=[x for x in rows if x["source"]==source and x["target"]==target]
            if len(selected)!=1: raise ValueError("Source/class counts must be unique.")
            count=float(selected[0]["draws"])
            if not math.isfinite(count) or count<0: raise ValueError("Invalid source/class count.")
            counts.append(count)
        n,p=counts
        if n+p<=0: raise ValueError("Empty source.")
        records.append({"source":source,"negative_draws":n,"melanoma_draws":p,
            "total_draws":n+p,"p_melanoma_given_source":p/(n+p)})
    n=sum(x["negative_draws"] for x in records);p=sum(x["melanoma_draws"] for x in records)
    if min(n,p)<=0: raise ValueError("Both classes are required.")
    scores=[round(x["p_melanoma_given_source"],12) for x in records]
    concordant=sum(a["melanoma_draws"]*b["negative_draws"]*(1. if scores[i]>scores[j] else .5 if scores[i]==scores[j] else 0.)
        for i,a in enumerate(records) for j,b in enumerate(records))
    cumulative_positive=cumulative_total=ap=0.
    for score in sorted(set(scores),reverse=True):
        block=[x for x,s in zip(records,scores) if s==score]
        block_positive=sum(x["melanoma_draws"] for x in block)
        cumulative_positive+=block_positive;cumulative_total+=sum(x["total_draws"] for x in block)
        ap+=block_positive/p*cumulative_positive/cumulative_total
    information=0.
    for row in records:
        ps=row["total_draws"]/(n+p)
        for key,py in (("negative_draws",n/(n+p)),("melanoma_draws",p/(n+p))):
            joint=row[key]/(n+p)
            if joint: information+=joint*math.log2(joint/(ps*py))
    return {"source_rows":records,"melanoma_prevalence":p/(n+p),"source_only_roc_auc":concordant/(p*n),
        "source_only_ap":ap,"mutual_information_bits":max(0.,information)}


class IndependenceVerifier(SourceVerifier):
    def __init__(self,output=DEFAULT):
        super().__init__(output)

    def run(self):
        if not (self.output/"study_complete.json").exists(): return super().run()
        path=self.output/"preflight_reference.json";reference=read(path);self.digest(path)
        origin=local(reference["origin_path"])
        self.check(origin==(ROOT/"artifacts/source_allocation_20261106/preflight_verification.json").resolve(),"Unexpected prior preflight reference")
        self.binding(origin,reference["origin_sha256"],"Prior preflight record changed")
        self.check(reference["kind"]=="external_completed_preflight" and reference["new_full_verifier_run"] is False and
            reference["all_bound_hashes_rechecked"] is True,"Historical preflight provenance changed")
        old=read(origin)
        self.check(old["status"]=="passed" and old["issues"]==[] and
            reference["checked_artifact_count"]==len(old["checked_sha256"]),"Prior preflight was not complete")
        self.binding(ORIGIN/"study_complete.json",old["original_study_complete_sha256"],"Original study completion changed")
        for name,sha in old["checked_sha256"].items(): self.binding(local(name),sha,f"Reused preflight artifact changed: {name}")
        for name in ("verify_source_allocation_study.py","verify_controlled_error_study.py"):
            self.digest(ROOT/name)
        return super().run()

    def software_evidence(self):
        super().software_evidence()
        path=self.output/"software_verification.json"
        if path.exists():
            for name,sha in read(path).get("reporting_source_sha256",{}).items():
                self.binding(ROOT/name,sha,f"Checked reporting source changed: {name}")
        for name in ("write_source_allocation_report.py","write_source_independence_report.py","test_write_source_independence_report.py"):
            self.digest(ROOT/name)

    def oof_evidence(self,marker,report,frame):
        origin=ORIGIN/"audit"
        allowed={ORIGIN/"data/base_training_manifest.csv",*[origin/name for name in
            ("audit_complete.json","audit_report.json","oof_predictions.csv","audited_lesions.csv")]}
        bindings={local(path):sha for path,sha in report["inputs_sha256"].items()}
        self.check(set(bindings)=={p.resolve() for p in allowed},"Historical OOF audit input scope changed")
        self.check(marker["inputs_sha256"]==report["inputs_sha256"],"Audit marker external inputs differ")
        for path,sha in bindings.items(): self.binding(path,sha,f"Fitting-only OOF evidence changed: {path.name}")
        old_complete=read(origin/"audit_complete.json")
        for name,key in (("oof_predictions.csv","input_sha256"),("audited_lesions.csv","outputs_sha256"),("audit_report.json","outputs_sha256")):
            self.binding(origin/name,old_complete[key][name],f"Original OOF completion binding differs: {name}")
        expected=frame[["source","lesion_id","split_group_id","target","diagnosis","diagnosis_label_available"]].drop_duplicates()
        scores=pd.read_csv(origin/"oof_predictions.csv");audited=pd.read_csv(origin/"audited_lesions.csv")
        for data in (scores,audited): self.same_rows(data,expected,list(expected),"Historical OOF is exactly original fitting identities")
        self.check(scores.study_role.eq("audit_oof").all() and set(scores.oof_fold)=={0,1},"Historical prediction role changed")
        self.check(scores.groupby("split_group_id").oof_fold.nunique().eq(1).all(),"Historical OOF group spans folds")
        prediction=scores.direct_probability.ge(scores.audit_threshold).astype(int)
        self.check(np.array_equal(prediction,scores.prediction) and scores.groupby("oof_fold").audit_threshold.nunique().eq(1).all(),"Historical OOF decisions were retuned")
        self.same_rows(scores,audited,list(expected)+["direct_probability","oof_fold","audit_threshold","prediction"],"OOF descriptive source predictions differ")
        fp=scores.target.eq(0)&prediction.eq(1);fn=scores.target.eq(1)&prediction.eq(0)
        self.compare({"recorded_ids":len(scores),"positive_ids":int(scores.target.sum()),"false_positives":int(fp.sum()),
            "false_negatives":int(fn.sum()),"new_thresholds_fitted":False,"candidate_weights_use_predictions":False},report["oof_summary"],"Historical OOF summary")
        negative=scores.loc[scores.target.eq(0)].assign(fp=fp)
        common=set.intersection(*(set(rows.diagnosis) for _,rows in negative.groupby("source")))
        retained=negative.loc[negative.diagnosis.isin(common)]
        diagnosis_weights=retained.diagnosis.value_counts(normalize=True).sort_index().to_dict()
        standard=report["diagnosis_standardization"]
        self.compare(sorted(common),standard["common_diagnoses"],"Shared fitting diagnoses")
        self.compare(diagnosis_weights,standard["pooled_diagnosis_weights"],"Pooled fitting diagnosis proportions")
        for source,rows in retained.groupby("source"):
            rates=rows.groupby("diagnosis").fp.mean()
            expected_row={"source":source,"support":len(rows),"raw_fpr":float(rows.fp.mean()),
                "standardized_fpr":float(sum(diagnosis_weights[d]*rates[d] for d in sorted(common)))}
            saved=[x for x in standard["by_source"] if x["source"]==source]
            self.check(len(saved)==1,"Diagnosis-standardized source missing or duplicated")
            if len(saved)==1: self.compare(expected_row,saved[0],"Independent diagnosis standardization")

    def source_audit(self,fitting):
        directory=self.output/"audit"
        self.marker(directory/"audit_complete.json")
        marker=read(directory/"audit_complete.json")
        report=read(directory/"source_independence_audit.json")
        self.check(report["input"]["sha256"]==PINS["base_training_manifest.csv"],"Source independence audit uses an unpinned input")
        self.binding(local(report["input"]["path"]),report["input"]["sha256"],"Source independence input changed")
        audit_inputs=marker["input_sha256"]
        if isinstance(audit_inputs,str):
            self.check(audit_inputs==report["input"]["sha256"],"Audit marker input differs")
        else:
            self.check(report["input"]["sha256"] in audit_inputs.values(),"Audit marker omits original fitting manifest")
            for path,sha in audit_inputs.items(): self.binding(local(path),sha,f"Audit evidence changed: {path}")
        self.check(report["training_only"] is True and report["scored_or_calibration_data_used"] is False and
            report["input"]["non_fitting_rows_used_for_statistics"] is False and marker["training_launched"] is False and
            marker["model_outputs_read"] is True and marker["historical_fitting_oof_predictions_read"] is True and
            marker["selection_calibration_or_scoring_predictions_read"] is False and marker["input_images_read"] is False,
            "Audit exceeded fitting metadata and historical fitting-OOF scope")
        self.check(bool(report["guards"]) and all(v is True for v in report["guards"].values()),"Source independence audit guard failed")
        for name,sha in report["code"].items(): self.binding(ROOT/name,sha,f"Source audit code changed: {name}")
        frame,counts,weights,probabilities=recompute_independence(fitting)
        self.oof_evidence(marker,report,frame)
        metadata_sha=object_sha(frame[list(META)].to_dict("records"))
        self.check(metadata_sha==marker["fitting_metadata_sha256"]==report["fitting_metadata_sha256"],"Audit fitting metadata digest differs")
        self.check(object_sha(frame[["source","image_id","original_fold","study_role"]].to_dict("records"))==report["fitting_role_identity_sha256"],"Audit role identity digest differs")
        self.check(len(report["source_class_counts"])==len(counts),"Source/class count coverage differs")
        for actual,saved in zip(counts,report["source_class_counts"]): self.compare(actual,saved,"Independent fitting source/class counts")
        exposure=pd.read_csv(directory/"fit_expected_exposure.csv")
        self.same_rows(exposure,frame,["source","image_id","lesion_id","target"],"Audit exposure image coverage")
        self.check([tuple(json.loads(p)) for p in exposure.patient_unit]==list(frame.patient_unit),"Audit patient-unit identities differ")
        joint={arm:joint_statistics(weights[arm]) for arm in ("control","candidate")}
        all_quotas={}
        for arm in ("control","candidate"):
            self.compare(weights[arm],read(directory/f"{arm}_source_weights.json"),f"Independent {arm} source weights")
            self.compare(weights[arm],report[f"{arm}_source_weights"],f"Audit reported {arm} weights")
            self.check(np.allclose(exposure[f"{arm}_probability"],probabilities[arm],rtol=0,atol=1e-15),f"{arm}: expected image probabilities differ")
            for stage,total in (("head",8000),("finetune",16000)):
                expected=[]
                for target,mass in ((0,3*total//4),(1,total//4)):
                    sources=sorted(weights[arm][str(target)])
                    expected += [{"source":s,"target":target,"draws":int(n)} for s,n in
                        zip(sources,quota([weights[arm][str(target)][s] for s in sources],mass))]
                self.compare(expected,report["planned_stage_quotas"][arm][stage],f"{arm}/{stage}: planned quotas differ")
                all_quotas.setdefault(arm,{})[stage]=expected
        self.check(np.allclose(exposure.candidate_to_control_ratio,probabilities["candidate"]/probabilities["control"],rtol=0,atol=1e-12),"Audit exposure ratio differs")
        concentration=expected_mass_summary(frame,probabilities)
        self.compare(concentration,report["expected_mass_summaries"],"Independent expected exposure concentration")
        self.compare(joint["control"]["source_marginal"],joint["candidate"]["source_marginal"],"Expected total source exposure changed")
        self.check(all(abs(p-.25)<1e-12 for p in joint["candidate"]["melanoma_fraction_given_source"].values()),"Candidate source reveals expected binary class")
        self.check(abs(joint["candidate"]["mutual_information_bits"])<1e-12,"Candidate source/class mutual information is nonzero")
        self.check(joint["control"]["mutual_information_bits"]>1e-8,"Trial does not change source/class association")
        _,_,historical,_=recompute_allocation(fitting)
        scenarios={arm:weights[arm] for arm in weights}
        scenarios["historical_recorded_lesion_allocation"]=historical["candidate"]
        for name,source_weights in scenarios.items():
            accumulated={(source,target):0 for target in (0,1) for source in source_weights[str(target)]}
            for total in (8000,16000):
                for target,mass in ((0,3*total//4),(1,total//4)):
                    sources=sorted(source_weights[str(target)])
                    for source,count in zip(sources,quota([source_weights[str(target)][s] for s in sources],mass)):
                        accumulated[(source,target)]+=int(count)
            rows=[{"source":source,"target":target,"draws":count} for (source,target),count in accumulated.items()]
            expected=source_only_statistics(rows);saved=report["source_label_association"][name]
            self.compare({k:v for k,v in expected.items() if k!="source_rows"},saved,f"Independent {name} source-only association")
            self.check(len(expected["source_rows"])==len(saved["source_rows"]),"Source-only association rows differ")
            for a,b in zip(expected["source_rows"],saved["source_rows"]): self.compare(a,b,f"{name}: source-only counts")
        ideal=source_only_statistics([{"source":s,"target":t,"draws":24000*(.25 if t else .75)*weights["candidate"][str(t)][s]}
            for t in (0,1) for s in weights["candidate"][str(t)]])
        self.compare({k:v for k,v in ideal.items() if k!="source_rows"},report["source_label_association"]["candidate_expected_without_integer_rounding"],"Expected factorized source-only association")
        for source in joint["control"]["source_marginal"]:
            totals={arm:sum(row["draws"] for stage in all_quotas[arm].values() for row in stage if row["source"]==source) for arm in weights}
            changes={stage:sum(x["draws"] for x in all_quotas["candidate"][stage] if x["source"]==source)-
                sum(x["draws"] for x in all_quotas["control"][stage] if x["source"]==source) for stage in ("head","finetune")}
            expected={"source":source,"control_expected_source_probability":joint["control"]["source_marginal"][source],
                "candidate_expected_source_probability":joint["candidate"]["source_marginal"][source],
                "control_actual_draws":totals["control"],"candidate_actual_draws":totals["candidate"],
                "actual_draw_difference":totals["candidate"]-totals["control"],"stage_draw_differences":changes}
            saved=[x for x in report["expected_source_marginal_preservation"] if x["source"]==source]
            self.check(len(saved)==1,"Marginal source summary missing or duplicated")
            if len(saved)==1:self.compare(expected,saved[0],"Expected and rounded source marginal")
        return {"source_class_counts":counts,"source_weights":weights,"joint_statistics":joint,
            "expected_mass_summaries":concentration,"conditionals":"Uniform patient, recorded lesion, photo inside source/class; expected total source mass preserved.",
            "clinical_independence_claim":False},frame,weights,probabilities,report

    def sampling(self,seed,frame,weights,probabilities,training):
        result=super().sampling(seed,frame,weights,probabilities,training)
        control=read(self.output/"policies"/f"control_{seed}.json")
        candidate=read(self.output/"policies"/f"candidate_{seed}.json")
        for stage in ("head","finetune"):
            totals=[]
            for policy in (control,candidate):
                draws=np.asarray(policy["stages"][stage]["draw_indices"],dtype=int)
                totals.append(frame.iloc[draws].groupby("source").size())
            difference=(totals[1]-totals[0]).to_dict()
            self.check(all(abs(x)<=1 for x in difference.values()),f"{stage}: realized source marginal moved beyond integer rounding")
            if stage=="finetune": self.check(all(x==0 for x in difference.values()),"Fine-stage source totals changed")
            result.setdefault("source_total_rounding",{})[stage]={str(k):int(v) for k,v in difference.items()}
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args();verifier=IndependenceVerifier(args.output)
    if not (verifier.output/"study_complete.json").exists(): raise SystemExit("Study incomplete; no final verification written.")
    result={}
    try: result=verifier.run()
    except Exception as error: verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at":datetime.now(timezone.utc).isoformat(),"status":"passed" if not verifier.issues else "failed",
        "scope":"Independent artifact checks, factorized sampling reconstruction and point metric recomputation; no image reads, inference or threshold tuning.",
        "checks_performed":verifier.checks,"completion_markers_checked":len(verifier.markers),"artifact_hashes_checked":len(verifier.hashes),
        "checked_sha256":{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha for p,sha in sorted(verifier.hashes.items())},"issues":verifier.issues,
        "limitations":["Adaptive hypothesis after prior development outcomes; original control predictions preexist. This is not independent confirmation.",
            "Expected source/class independence is a sampling property, not a claim of causal mechanism or clinical patient independence.",
            "Bootstrap settings checked; confidence intervals not independently rerun; decoder outputs and optimizer updates not replayed.",
            "DERM recorded lesions include image proxies; missing identifiers prevent complete patient-independence claims."]})
    (verifier.output/"final_verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","checks_performed","completion_markers_checked","artifact_hashes_checked","issues")},indent=2))
    if verifier.issues: raise SystemExit(1)


if __name__=="__main__": main()
