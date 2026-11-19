"""Independent verification of one bounded, label-blind BCN border experiment.

Reads saved metadata and predictions, never original image bytes or GPU.
Producer audit, preprocessing, sampler, trainer and evaluator are not imported.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
import pandas as pd
from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, META, PINS,
    NATURAL_SHA, ARMS, KEYS, IDENTITY, read, local, instant, object_sha,
    recompute_allocation, scheduled_indices)
from verify_positive_tail_study_postrun import PositiveTailVerifier,selection_gate

DEFAULT=ROOT/"artifacts/bcn_border_20261106"
BORDER_FIELDS={"border_treatment","border_policy","border_preprocessing_sha256","border_training_wrapper_sha256"}

def plan_fingerprint(value):
    """The producer plan uses default JSON separators; policy hashes are compact."""
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()

def independent_trim_box(height,width,support_box):
    """Reconstruct deterministic bounds from saved bright-support extrema."""
    if min(height,width)<1:raise ValueError("Nonpositive image extent.")
    if support_box is None:return (0,0,height,width)
    y0,x0,y1,x1=map(int,support_box)
    if not (0<=y0<y1<=height and 0<=x0<x1<=width):raise ValueError("Invalid bright support box.")
    margin=min(y0/height,(height-y1)/height,x0/width,(width-x1)/width)
    fraction=max(0.,min(.10,margin-.02))
    dy,dx=math.floor(fraction*height),math.floor(fraction*width)
    return (dy,dx,height-2*dy,width-2*dx)

def bcn_gate(scoring):
    """Strictly improve BCN specificity at frozen thresholds, with no threshold search."""
    return bool(scoring["candidate"]["by_source"]["BCN20000"]["specificity"]>
        scoring["control"]["by_source"]["BCN20000"]["specificity"])

class BCNBorderVerifier(PositiveTailVerifier):
    def __init__(self,output=DEFAULT):
        super().__init__(output)

    def digest(self,path):
        path=Path(path).resolve()
        if path.parent==(self.output/"audit").resolve() and re.fullmatch(r"context_sheet_[1-4]\.png",path.name):
            if path not in self.hashes:
                with path.open("rb") as stream:self.hashes[path]=hashlib.file_digest(stream,"sha256").hexdigest()
            return self.hashes[path]
        return super().digest(path)

    def border_recipe(self,value,arm):
        if arm=="control":
            self.check(not any(key in value for key in BORDER_FIELDS),"Control preprocessing changed.")
            return
        self.check(value.get("border_treatment")=="symmetric_dark_trim_v1","Candidate border treatment differs.")
        policy=value.get("border_policy",{})
        self.check(policy.get("name")=="symmetric_dark_trim_v1" and policy.get("dark_rgb_max")==20
            and policy.get("margin_fraction")==.02 and policy.get("max_trim_fraction")==.10
            and policy.get("all_black")=="unchanged","Candidate border rule differs.")
        self.binding(ROOT/"bcn_border_preprocessing.py",value.get("border_preprocessing_sha256"),"Border implementation changed.")
        self.binding(ROOT/"train_bcn_border.py",value.get("border_training_wrapper_sha256"),"Training border wrapper changed.")

    def image_aggregation(self,directory,manifest,selected_sha,role):
        result=super().image_aggregation(directory,manifest,selected_sha,role)
        arm="candidate" if directory.parent.name=="candidate" else "control"
        plan=read(directory/"inference_plan.json")
        self.border_recipe(plan,arm)
        self.digest(directory/"inference_plan.json")
        return result

    def border_audit(self,fitting):
        directory=self.output/"audit"
        report=read(directory/"audit.json");marker=read(directory/"audit_complete.json")
        self.marker(directory/"audit_complete.json")
        self.check(report.get("training_only") is True and report.get("scored_or_calibration_data_used") is False,
            "BCN audit inspected non-fitting outcomes.")
        fit_path=ORIGIN/"audit/fit_manifest.csv"
        self.binding(fit_path,report["input"]["sha256"],"BCN audit fitting reference changed.")
        self.check(local(report["input"]["path"])==fit_path.resolve() and
            report["input"]["non_fitting_rows_used_for_statistics"] is False,"BCN audit fitting scope changed.")
        fit=pd.read_csv(fit_path,low_memory=False)
        self.same_rows(fit,fitting,IDENTITY,"BCN audit original fitting identities.",["source","image_id"])
        self.check(fit.study_role.eq("fit").all() and fit.original_fold.isin([2,3,4]).all(),"BCN audit reads non-fitting images.")
        self.check(report.get("guards") and all(x is True for x in report["guards"].values()),"BCN audit guard failed.")
        self.check(report["inputs_sha256"]==marker["inputs_sha256"],"BCN audit input bindings disagree.")
        for name,sha in report["inputs_sha256"].items():
            path=local(name)
            self.check(path in {(ORIGIN/"data/base_training_manifest.csv").resolve(),(ORIGIN/"final_verification.json").resolve()}
                or path.is_relative_to((ORIGIN/"audit").resolve()),"BCN audit evidence escapes fitting-only reference.")
            self.binding(path,sha,"BCN audit input changed.")
        frame,_,allocations,masses=recompute_allocation(fitting)
        rule=report["rule"]
        self.check(rule["name"]=="symmetric_dark_trim_v1" and rule["threshold"]==20
            and rule["padding_fraction"]==.02 and rule["maximum_trim_fraction_each_side"]==.10
            and rule["source_or_label_condition"] is False,"Unplanned BCN intervention.")
        for name,sha in report["code_sha256"].items():self.binding(ROOT/name,sha,"Audit source changed.")
        rows=pd.read_csv(directory/"feasibility.csv")
        self.same_rows(rows,fit.loc[fit.source.eq("BCN20000")],["source","image_id","lesion_id","sha256","target","diagnosis","width","height"],
            "Feasibility image identities.",["source","image_id"])
        for row in rows.itertuples():
            support=None if row.all_dark_fallback else (row.support_top_margin,row.support_left_margin,
                row.height-row.support_bottom_margin,row.width-row.support_right_margin)
            dy,dx,h,w=independent_trim_box(row.height,row.width,support)
            self.check((row.trim_y,row.trim_x)==(dy,dx),"Saved trim differs from source-blind formula.")
            self.check(row.bright_pixels_removed==0 and row.maximum_removed_channel<=20,"Audited support pixels lost.")
            removed=row.height*row.width-h*w
            self.check(row.removed_pixels==removed and math.isclose(row.area_removed_fraction,removed/(row.height*row.width),abs_tol=1e-12),
                "Audited removed area differs.")
            self.check(bool(row.changed)==bool(dx or dy),"Audited changed indicator differs.")
        self.compare({"changed_images":int(rows.changed.sum()),"changed_lesions":int(rows.loc[rows.changed].lesion_id.nunique()),
            "mean_area_removed":float(rows.area_removed_fraction.mean()),"maximum_area_removed":float(rows.area_removed_fraction.max()),
            "all_dark_fallback_images":int(rows.all_dark_fallback.sum()),"zero_bright_pixel_loss":True},report["feasibility"],"Independent feasibility counts.")
        other=pd.read_csv(directory/"applicability.csv")
        expected=pd.concat([fit.loc[fit.source.eq(source)].sort_values(["sha256","image_id"]).head(128)
            for source in ("HAM10000","DERM12345")],ignore_index=True)
        self.same_rows(other,expected,["source","image_id","lesion_id","sha256","target","diagnosis","width","height"],
            "Other-source fixed fitting applicability sample.",["source","image_id"])
        for row in other.itertuples():
            support=None if row.all_dark_fallback else (row.support_top_margin,row.support_left_margin,
                row.height-row.support_bottom_margin,row.width-row.support_right_margin)
            dy,dx,h,w=independent_trim_box(row.height,row.width,support)
            self.check((row.trim_y,row.trim_x)==(dy,dx) and row.bright_pixels_removed==0 and 0<=row.maximum_removed_channel<=20,
                "Other-source preservation or fixed trim differs.")
        self.audit_associations(directory,report)
        review=read(directory/"visual_review.json");self.digest(directory/"visual_review.json")
        self.check(review["approved_for_bounded_research"] is True and review["clinical_context_preservation_proven"] is False,
            "Visual context review missing or overclaimed.")
        self.check(set(report["visual_context"]["sheets"])<=set(review["reviewed_files_sha256"]),"Visual review omits contact sheets.")
        contact=pd.read_csv(directory/"contact_sheet_manifest.csv")
        identity=["source","image_id","lesion_id","sha256","target","diagnosis"]
        matched=contact[identity].merge(fit[identity],on=identity,validate="many_to_one")
        self.check(len(matched)==len(contact)==report["visual_context"]["cases"],"Context images are not the recorded fitting sample.")
        for name,sha in review["reviewed_files_sha256"].items():
            path=(directory/name).resolve()
            if self.check(path.is_relative_to(directory.resolve()),"Visual review path escapes audit."):
                self.binding(path,sha,"Reviewed context sheet changed.")
        summary={"completed_at_utc":report["completed_at_utc"],"training_only":True,
            "scored_or_calibration_data_used":False,"image_preservation_replayed":False}
        return summary,frame,allocations["control"],{"control":masses["control"],"candidate":masses["control"]}

    def sampling(self,seed,frame,weights,probabilities,training):
        policies={arm:read(self.output/"policies"/f"{arm}_{seed}.json") for arm in ("control","candidate")}
        self.check(policies["control"]==policies["candidate"],"Border experiment changed sampling.")
        results={}
        for arm,policy in policies.items():
            self.check(policy["version"]==1 and policy["kind"]=="source_class_patient_lesion_photo"
                and policy["positive_fraction"]==.25,"Border experiment changed sampling family.")
            self.check(policy["content_sha256"]==object_sha({k:v for k,v in policy.items() if k!="content_sha256"}),"Policy digest mismatch.")
            self.check(policy["metadata_sha256"]==object_sha(frame[list(META)].to_dict("records")),"Policy fitting identity mismatch.")
            self.compare(weights,policy["source_probabilities_given_class"],"Border source/class probabilities.")
            self.check([(x["source"],x["image_id"]) for x in policy["images"]]==list(zip(frame.source,frame.image_id)),
                "Policy image identities differ.")
            self.check(np.allclose([x["expected_probability"] for x in policy["images"]],probabilities[arm],rtol=0,atol=1e-15),
                "Policy image probability differs.")
            counts=Counter()
            for stage,epochs,stage_seed in (("head",2,seed),("finetune",4,seed+1000003)):
                spec=policy["stages"][stage];draws=np.asarray(spec["draw_indices"],dtype=int)
                self.check(spec["epochs"]==epochs and spec["steps_per_epoch"]==1000 and spec["batch_size"]==4
                    and spec["seed"]==stage_seed,"Border schedule budget or seed differs.")
                expected=scheduled_indices(frame,probabilities[arm],weights,stage_seed,epochs*4000)
                self.check(np.array_equal(draws,expected),"Border image draw sequence differs.")
                counts.update(zip(frame.iloc[draws].source,frame.iloc[draws].target))
            exposure=read(training[arm]["run"]/"sampling_exposure_consumed.json")
            self.check(exposure["draws"]==24000 and counts==Counter({(x["source"],x["target"]):x["draws"] for x in exposure["class_source"]}),
                "Consumed border exposure differs from fixed schedule.")
            results[arm]={"draws":exposure["draws"],"class_source":exposure["class_source"]}
        return results

    def audit_associations(self,directory,report):
        original=ORIGIN/"audit"
        lesions=pd.read_csv(original/"audited_lesions.csv")
        negative=lesions.loc[lesions.source.eq("BCN20000") & lesions.target.eq(0)]
        strata=[]
        for (fold,diagnosis),rows in negative.groupby(["oof_fold","diagnosis"],sort=True):
            result={"oof_fold":int(fold),"diagnosis":diagnosis,"total":len(rows)}
            for flag,label in ((False,"low_border"),(True,"high_border")):
                subset=rows.loc[rows.high_border_dark.eq(flag)]
                result[label+"_n"]=len(subset);result[label+"_fp"]=int(subset.false_positive.sum())
                result[label+"_fpr"]=float(subset.false_positive.mean()) if len(subset) else None
            result["fpr_change"]=(result["high_border_fpr"]-result["low_border_fpr"]
                if result["high_border_n"] and result["low_border_n"] else None)
            strata.append(result)
        standards=[]
        for fold in sorted(negative.oof_fold.unique()):
            values=[r for r in strata if r["oof_fold"]==fold and r["fpr_change"] is not None]
            count=sum(r["total"] for r in values)
            standards.append({"oof_fold":int(fold),"standardized_fpr_change":sum(r["total"]*r["fpr_change"] for r in values)/count,
                "supported_negatives":count})
        self.compare(strata,report["associations"]["within_diagnosis_fold"],"Independent BCN diagnosis/border association.")
        self.compare(standards,report["associations"]["diagnosis_standardized"],"Independent BCN standardized association.")
        images=pd.read_csv(original/"oof_image_predictions.csv")
        geometry=pd.read_csv(original/"image_descriptors.csv")
        joined=images.merge(geometry,on=["source","image_id","lesion_id","sha256"],validate="one_to_one")
        self.check(len(joined)==len(images) and joined.study_role.eq("audit_oof").all(),"OOF image/geometry coverage differs.")
        score=np.clip(joined.direct_probability.to_numpy(float),1e-6,1-1e-6)
        joined["logit"]=np.log(score/(1-score));joined["border"]=joined.border_dark_fraction.ge(.5)
        pairs=[];summary=[]
        from scipy.stats import wilcoxon
        for (target,fold),rows in joined.loc[joined.source.eq("BCN20000")].groupby(["target","oof_fold"]):
            table=rows.groupby(["lesion_id","border"]).logit.mean().unstack()
            if False not in table or True not in table:continue
            table=table.dropna(subset=[False,True]);delta=table[True]-table[False]
            for identity,value in delta.items():pairs.append({"lesion_id":identity,"target":int(target),"oof_fold":int(fold),
                "low_border_mean_logit":float(table.loc[identity,False]),"high_border_mean_logit":float(table.loc[identity,True]),"logit_change":float(value)})
            summary.append({"target":int(target),"oof_fold":int(fold),"paired_lesions":len(table),"mean_logit_change":float(delta.mean()),
                "median_logit_change":float(delta.median()),"positive_change_fraction":float(delta.gt(0).mean()),
                "wilcoxon_p_descriptive":float(wilcoxon(delta).pvalue) if delta.ne(0).any() else 1.})
        self.compare(summary,report["associations"]["within_same_lesion"],"Independent same-lesion association.")
        self.same_rows(pd.DataFrame(pairs),pd.read_csv(directory/"within_lesion_pairs.csv"),list(pairs[0]),"Same-lesion pair records.",
            ["target","oof_fold","lesion_id"])

    def score_pair(self,seed,plan,training,report):
        # Verify the original gates independently first, then the added BCN gate.
        original_report=dict(report)
        original_report["pilot_success"]=all(x["passed"] for x in report["comparisons"].values())
        result=super().score_pair(seed,plan,training,original_report)
        original=result["pilot_success"];bcn=bcn_gate(result["scoring"])
        self.check(report["original_primary_gates_passed"]==original,"Original gate disclosure differs.")
        self.check(report["bcn_specificity_strictly_higher_vs_control"]==bcn,"Added BCN gate differs.")
        result["original_primary_gates_passed"]=original
        result["bcn_specificity_strictly_higher_vs_control"]=bcn
        result["pilot_success"]=bool(original and bcn)
        self.check(report["pilot_success"]==result["pilot_success"],"Joint BCN acceptance differs.")
        return result

    def seed(self,seed,plan,frame,weights,probabilities,expected_splits):
        pair=self.output/f"seed_{seed}";report=read(pair/"report.json")
        self.check(report["seed"]==seed and report["plan_fingerprint"]==plan_fingerprint(plan),"BCN border report plan/seed differs")
        training={arm:self.reused_control(pair,expected_splits,plan) if seed==42 and arm=="control" else
            self.training(pair/arm,expected_splits,plan["preregistered_at"],self.output/"policies"/f"{arm}_{seed}.json") for arm in ("control","candidate")}
        initial=read(pair/"matched_initialization.json")
        self.check(training["control"]["initialization"]==training["candidate"]["initialization"]==initial["initialization"],"BCN border matched initialization differs")
        self.check(read(training["control"]["run"]/"metadata_schema.json")==read(training["candidate"]["run"]/"metadata_schema.json"),"BCN border matched metadata schema differs")
        allowed={"manifest","fold_assignments","output_root","sampling_policy_file","sampling_policy_file_sha256","resume_run_dir",*BORDER_FIELDS}
        recipes=[{k:v for k,v in training[arm]["config"].items() if k not in allowed} for arm in ("control","candidate")]
        self.check(recipes[0]==recipes[1],"BCN border comparison changed an unplanned training factor")
        for arm,tr in training.items():
            self.check(tr["config"]["seed"]==seed,"BCN border seed differs")
            self.check(read(self.output/"policies"/f"{arm}_{seed}.json")["metadata_age_median"]==read(tr["run"]/"metadata_schema.json")["age_median"],"BCN border preprocessing metadata differs")
        for arm,tr in training.items():
            self.border_recipe(tr["config"],arm)
            if arm=="candidate":
                for key in BORDER_FIELDS:self.check(tr["config"].get(key)==plan[key],"Candidate preprocessing differs from frozen plan.")
        gate=read(pair/"inner_selection_gate.json");self.digest(pair/"inner_selection_gate.json")
        selected={arm:training[arm]["selected"] for arm in training}
        passed=selection_gate(selected["control"],selected["candidate"])
        self.check(passed==gate["passed"]==report["inner_selection_gate_passed"],"Inner-only eligibility gate differs")
        self.compare({"control_score":selected["control"]["score"],"candidate_score":selected["candidate"]["score"],
            "selected_candidate_stage":selected["candidate"]["stage"],"selected_candidate_epoch":selected["candidate"]["epoch_one_based"],
            "calibration_or_scoring_used":False},gate,"Frozen inner-selection gate evidence")
        for arm in training:
            directory=training[arm].get("origin",pair/arm)
            self.binding(directory/"selection.json",gate[f"{arm}_selection_sha256"],"Inner gate selection input changed")
            self.check(max(instant(x["finished_at"]) for x in training[arm]["attempts"] if x.get("status")=="complete")<=instant(gate["evaluated_at"]),"Inner gate evaluated before training completed")
        self.compare(gate,report["selection_gate"],"Report inner-selection gate differs")
        result={"inner_selection_gate_passed":passed,"outer_evaluation_skipped":not passed,"training":{},
            "sampling":self.sampling(seed,frame,weights,probabilities,training)}
        for arm,tr in training.items():
            result["training"][arm]={"selected":tr["selected"],"budgets":tr["budgets"],"initialization_sha256":tr["initialization"]["sha256"],"reused":seed==42 and arm=="control"}
            if "callback_policy" in tr:result["training"][arm]["callback_policy"]=tr["callback_policy"]
        self.check(report["outer_evaluation_skipped"]==(not passed),"Outer evaluation gate disclosure differs")
        if not passed:
            self.check(report["pilot_success"] is False and report["comparisons"]=={},"Inner-rejected pair reported outer success")
            self.check(not any(key in report for key in ("scoring","calibration","thresholds","bootstrap")),"Outer metrics invented for an inner-rejected pair")
            for name in ("frozen_operating_policy.json","calibration_scores.csv","scoring_scores.csv","scored_decisions.csv"):
                self.check(not (pair/name).exists(),"Inner-rejected pair produced outer artifacts")
            for arm in ("control","candidate"):
                for name in ("calibration","scoring","calibration.attempts.json","scoring.attempts.json","scoring_policy_binding.json"):
                    self.check(not (pair/arm/name).exists(),"Fresh outer inference ran after failed inner gate")
            self.check(report.get("bcn_specificity_strictly_higher_vs_control") is None,"Unscored BCN gate must be undefined")
            result["pilot_success"]=False;result["comparisons"]={}
            result["bcn_specificity_strictly_higher_vs_control"]=None
        else:
            for arm in ("candidate",) if seed==42 else ("control","candidate"):
                attempts=self.attempts(pair/arm/"calibration.attempts.json")
                self.check(instant(gate["evaluated_at"])<=min(instant(x["started_at"]) for x in attempts),"Fresh calibration preceded inner gate")
            result.update(self.score_pair(seed,plan,training,report))
        return result


    def software_evidence(self):
        SourceVerifier.software_evidence(self)
        software=read(self.output/"software_verification.json")
        self.check(all(x.get("log") in software["logs_sha256"] for x in software["checks"]),"Software log missing.")
        for name,sha in software.get("reporting_source_sha256",{}).items():self.binding(ROOT/name,sha,"Checked reporting code changed.")
        for name,sha in software.get("attempt_records_sha256",{}).items():
            path=(self.output/name).resolve()
            if self.check(path.is_relative_to(self.output),"Software attempt escapes output"):self.binding(path,sha,"Software attempt changed.")
        for name in ("verify_bcn_border_study.py","test_verify_bcn_border_study.py","write_bcn_border_report.py","test_write_bcn_border_report.py"):
            self.digest(ROOT/name)

    def run(self):
        if not (self.output/"study_complete.json").exists():raise ValueError("BCN border study is not complete.")
        for path in sorted(self.output.rglob("*_complete.json")):self.marker(path)
        plan=self.frozen_plan(self.output,"experiment_plan.json")
        self.digest(self.output/"experiment_plan.json");self.preflight()
        self.check(not any(name in plan for name in ("program_intent","fallback_activation","first_study")),"BCN border study misrepresented as an earlier fallback")
        self.check(not (self.output/"fallback_activation.json").exists(),"Unplanned fallback activation in BCN border study")
        self.check(plan["pilot_seed"]==42 and plan["conditional_repeat_seeds"]==[137,314] and plan["maximum_new_training_runs"]==5,"BCN border trial exceeds fixed candidate/seed count")
        self.check(plan["test_inference"] is False and plan["independent_confirmation_eligible"] is False and plan["automatic_promotion"] is False,"BCN border study exceeds development-only scope")
        for name,expected in PINS.items():self.binding(self.output/"data"/name,expected,f"BCN border pinned partition changed: {name}")
        base=pd.read_csv(self.output/"data/base_training_manifest.csv",low_memory=False)
        fitting=base.loc[base.study_role.eq("fit")].copy();test=base.loc[base.original_fold.eq(0)].copy()
        selection=pd.read_csv(self.output/"data/model_selection_manifest.csv",low_memory=False)
        calibration=pd.read_csv(self.output/"data/calibration_manifest.csv",low_memory=False)
        scored=pd.read_csv(self.output/"data/scored_manifest.csv",low_memory=False)
        audit,frame,weights,probabilities=self.border_audit(fitting)
        self.compare({"control":weights,"candidate":weights},plan["source_weights"],"BCN border source/class probabilities changed")
        self.check(instant(audit["completed_at_utc"])<=instant(plan["preregistered_at"]),"BCN border audit followed registration")
        roles=[fitting,selection,calibration,scored,test]
        for i,a in enumerate(roles):
            for b in roles[:i]:
                for key in ("split_group_id","lesion_id","sha256","image_id"):
                    self.check(not set(a[key])&set(b[key]),f"BCN border partition overlap: {key}")
                def patients(rows):return {(str(s),str(p).strip()) for s,p in zip(rows.source,rows.patient_id)
                    if not pd.isna(p) and str(p).strip().lower() not in {"","nan","none","null","unknown"}}
                self.check(not patients(a)&patients(b),"BCN border known patients cross roles")
        self.check(read(self.output/"baseline/baseline_verification.json")["checkpoint_sha256"]==NATURAL_SHA,"BCN border natural reference lineage changed")
        self.digest(self.output/"baseline/baseline_verification.json")
        self.binding(self.output/"baseline/natural_canonical_scores.csv",self.digest(ORIGIN/"baseline/natural_canonical_scores.csv"),"BCN border natural cache changed")
        self.binding(ROOT/"artifacts/natural_lesion_20261006/training/run_20261006_174318/best_finetune_model.keras",NATURAL_SHA,"Natural reference checkpoint changed")
        completed=read(self.output/"study_result.json");seeds=[int(x) for x in completed["completed_seeds"]]
        self.check(seeds in ([42],[42,137,314]),"Invalid completed budget seed set")
        results={str(seed):self.seed(seed,plan,frame,weights,probabilities,{"train":fitting,"val":selection,"test":test}) for seed in seeds}
        authorized=results["42"]["pilot_success"]
        self.check(seeds==([42,137,314] if authorized else [42]),"BCN border repeat rule violated")
        self.check(completed["unattempted_seeds"]==([] if authorized else [137,314]),"BCN border unattempted-seed disclosure differs")
        unscored=[seed for seed in seeds if results[str(seed)]["outer_evaluation_skipped"]]
        self.check(completed["unscored_seeds"]==unscored,"Inner-rejected/unscored seed disclosure differs")
        if not authorized:
            self.check(completed["decision"].get("accepted") is False,"Failed budget pilot accepted")
            self.check(not (self.output/"seed_137").exists() and not (self.output/"seed_314").exists(),"BCN border repeats launched after failed pilot")
        elif unscored:
            self.check(completed["decision"].get("accepted") is False and completed["decision"].get("robust_development_success",False) is False,"Inner-rejected repeat was treated as robust success")
        else:
            comparisons={}
            for reference in ("control","natural_reference"):
                values=[results[str(seed)]["comparisons"][reference] for seed in seeds]
                reduction=float(np.mean([x["false_positive_reduction_fraction"] for x in values]))
                checks={"every_seed_sensitivity_and_source_limits":all(x["gates"]["scoring_sensitivity_at_least_95_percent"] and x["gates"]["all_source_regression_limits_pass"] for x in values),
                    "every_seed_no_extra_misses_and_higher_accuracies":all(x["gates"]["no_additional_total_false_negatives"] and x["gates"]["overall_accuracy_strictly_higher"] and x["gates"]["balanced_accuracy_strictly_higher"] for x in values),
                    "mean_paired_false_positive_reduction_at_least_20_percent":reduction>=.20-1e-12,
                    "every_seed_bootstrap_specificity_lower_bound_positive":all(read(self.output/f"seed_{seed}/report.json")["bootstrap"]["comparisons"][reference]["specificity_change"]["lower_95"]>0 for seed in seeds)}
                comparisons[reference]={"checks":checks,"passed":all(checks.values()),"mean_paired_false_positive_reduction":reduction}
            self.compare(comparisons,completed["decision"]["comparisons"],"Independent budget repeated-seed acceptance")
            original=all(x["passed"] for x in comparisons.values())
            every_bcn=all(results[str(seed)]["bcn_specificity_strictly_higher_vs_control"] for seed in seeds)
            self.check(completed["decision"]["original_robust_development_success"]==original,"Original robust decision differs")
            self.check(completed["decision"]["every_seed_bcn_specificity_strictly_higher"]==every_bcn,"Repeated BCN decision differs")
            self.check(completed["decision"]["robust_development_success"]==(original and every_bcn),"BCN robust decision differs")
            self.check(completed["decision"]["accepted"]==(original and every_bcn),"BCN acceptance differs")
        new_runs=list(self.output.glob("seed_*/*/training/run_*"))
        self.check(len(new_runs)==(5 if authorized else 1) and len(new_runs)<=5,"Bounded BCN border new-run count changed")
        self.check(completed["independent_confirmation"] is False and completed["automatic_promotion"] is False,"BCN border study promoted unsupported claims")
        status=read(self.output/"status.json");self.digest(self.output/"status.json")
        self.check(status["status"]=="complete" and status["completed_seeds"]==seeds,"BCN border terminal status differs")
        self.software_evidence()
        return {"audit":audit,"completed_seeds":seeds,"unscored_seeds":unscored,"new_training_runs":len(new_runs),
            "seeds":results,"repeats_authorized_by_recomputed_primary_gates":authorized}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args();verifier=BCNBorderVerifier(args.output)
    if not (verifier.output/"study_complete.json").exists():raise SystemExit("Study incomplete; final verification not written.")
    result={}
    try:result=verifier.run()
    except Exception as error:verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at":datetime.now(timezone.utc).isoformat(),"status":"passed" if not verifier.issues else "failed",
        "scope":"Independent fitting-only audit bindings, preprocessing metadata, exact matched exposure, training budget, chronology and point-metric verification; no original images or GPU inference.",
        "checks_performed":verifier.checks,"completion_markers_checked":len(verifier.markers),"artifact_hashes_checked":len(verifier.hashes),
        "checked_sha256":{str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):sha for path,sha in sorted(verifier.hashes.items())},
        "issues":verifier.issues,"limitations":["Development groups and historical control are reused, not independent confirmation.",
            "Saved geometry preservation evidence is checked; original pixels are not reopened by this verifier.",
            "Bootstrap configuration and bindings are checked; intervals are not independently rerun.",
            "Missing patient identities prevent complete patient independence claims."]})
    path=verifier.output/"final_verification.json"
    if path.exists():raise SystemExit("Existing final verification is preserved; archive its attempt before rerunning.")
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","checks_performed","completion_markers_checked","artifact_hashes_checked","issues")},indent=2))
    if verifier.issues:raise SystemExit(1)

if __name__=="__main__":main()

