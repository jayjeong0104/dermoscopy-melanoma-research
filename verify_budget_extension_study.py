"""Independently verify the finite, conditional training-budget extension study.

Reads saved metadata, checkpoints and predictions; never original images or GPU.
Production sampler/training/evaluation modules are deliberately not imported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, META, PINS, NATURAL_SHA,
    ARMS, KEYS, IDENTITY, read, local, instant, ordered, object_sha, recompute_allocation,
    scheduled_indices, quota, threshold_for, point_metrics, operating_gates,
    freeze_chronology, reused_control_chronology)

DEFAULT=ROOT/"artifacts/budget_extension_20261106"
FIRST=ROOT/"artifacts/source_independence_20261106"
INTENT=ROOT/"artifacts/improvement_program_20261106.json"
INTENT_SHA="8b218c81dcbffc41c9ebf383b218c3cc7731f49866b7c3a8380e26d14ff7b45b"
FIRST_PLAN_SHA="3e5d0e6d53a7b598e141e0c9dc97f5951028d9d0c481a12fc60e000a457b3468"


def extension_schedule(frame,probabilities,weights,seed):
    return {"head":scheduled_indices(frame,probabilities,weights,seed,8000),
        "prefix":scheduled_indices(frame,probabilities,weights,seed+1000003,16000),
        "append":scheduled_indices(frame,probabilities,weights,seed+2000006,32000)}


def selection_gate(control,candidate):
    return (math.isfinite(control["score"]) and math.isfinite(candidate["score"]) and
        candidate["score"]>control["score"] and candidate["stage"]=="finetune" and
        4<candidate["epoch_one_based"]<=12)


def fallback_trigger(report):
    passed=all(operating_gates(report["scoring"]["candidate"],report["scoring"][reference])["passed"]
        for reference in ("control","natural_reference"))
    if passed!=report["pilot_success"]:raise ValueError("First pilot decision differs from its metrics.")
    return not passed


def validate_callback_policy(policy,fine_epochs):
    if fine_epochs not in (4,12):raise ValueError("Unplanned callback training budget.")
    expected={"version":1,"kind":"original_plateau_patience_with_bounded_training","stages":{}}
    for stage,plateau,stopping in (("head",1,3),("finetune",2,12 if fine_epochs==12 else 5)):
        expected["stages"][stage]={"stage":stage,"monitor":"val_operating_score","mode":"max","plateau_patience":plateau,
            "plateau_factor":.4,"minimum_learning_rate":1e-7,"early_stopping_patience":stopping,
            "budget_observer_unchanged":True}
    if policy!=expected:raise ValueError("Callback policy changes the original LR schedule or bounded stopping.")
    return policy


def validate_extension_policy(frame,weights,probabilities,short,long,seed):
    """Validate the unchanged original prefix and separately randomized append."""
    expected=extension_schedule(frame,probabilities,weights,seed)
    for policy in (short,long):
        if policy["positive_fraction"]!=.25 or policy["source_probabilities_given_class"]!=weights:
            raise ValueError("Budget extension changed class or source probabilities.")
        if policy["metadata_sha256"]!=object_sha(frame[list(META)].to_dict("records")):
            raise ValueError("Budget policy fitting metadata differs.")
        if policy["content_sha256"]!=object_sha({k:v for k,v in policy.items() if k!="content_sha256"}):
            raise ValueError("Budget policy content hash differs.")
        if [(x["source"],x["image_id"]) for x in policy["images"]]!=list(zip(frame.source,frame.image_id)):
            raise ValueError("Budget policy image identities differ.")
        if not np.allclose([x["expected_probability"] for x in policy["images"]],probabilities,rtol=0,atol=1e-15):
            raise ValueError("Budget policy conditional image probabilities differ.")
        if set(policy["stages"])!={"head","finetune"}: raise ValueError("Budget stages differ.")
    if short["version"]!=1 or short["kind"]!="source_class_patient_lesion_photo":
        raise ValueError("Original short policy is not v1.")
    if long["version"]!=3 or long["kind"]!="control_budget_extension":
        raise ValueError("Extension policy is not v3.")
    if long["original_policy_content_sha256"]!=short["content_sha256"] or long["metadata_age_median"]!=short["metadata_age_median"]:
        raise ValueError("Extension is not bound to the original short policy.")
    for policy,fine_epochs in ((short,4),(long,12)):
        for stage,epochs,stage_seed in (("head",2,seed),("finetune",fine_epochs,seed+1000003)):
            spec=policy["stages"][stage]
            if (spec["epochs"],spec["steps_per_epoch"],spec["batch_size"],spec["seed"])!=(epochs,1000,4,stage_seed):
                raise ValueError("Budget policy stage settings differ.")
    if short["stages"]["head"]!=long["stages"]["head"]:
        raise ValueError("Original head schedule changed.")
    if not np.array_equal(short["stages"]["head"]["draw_indices"],expected["head"]) or not np.array_equal(short["stages"]["finetune"]["draw_indices"],expected["prefix"]):
        raise ValueError("Short schedule differs from original seed.")
    fine=np.asarray(long["stages"]["finetune"]["draw_indices"])
    if len(fine)!=48000 or not np.array_equal(fine[:16000],expected["prefix"]):
        raise ValueError("Original fine prefix changed.")
    if not np.array_equal(fine[16000:],expected["append"]):
        raise ValueError("Appended fine schedule differs.")
    if (long["original_finetune_draws"],long["appended_seed"],long["appended_draws"])!=(16000,seed+2000006,32000):
        raise ValueError("Appended budget or seed differs.")
    if long["base_finetune_prefix_sha256"]!=object_sha(expected["prefix"].tolist()) or long["appended_draw_indices_sha256"]!=object_sha(expected["append"].tolist()):
        raise ValueError("Prefix or append identity hash differs.")
    return expected


class BudgetVerifier(SourceVerifier):
    def __init__(self,output=DEFAULT):
        super().__init__(output)
        self.training_cache={}

    def training(self,directory,expected,plan_at,policy_path):
        directory=Path(directory).resolve()
        if directory in self.training_cache:return self.training_cache[directory]
        marker=read(directory/"training_complete.json");run=local(marker["run_dir"])
        self.check(run.parent==(directory/"training").resolve(),"Budget run escapes its arm directory")
        config=read(run/"run_config.json")
        extended=directory.name=="candidate";fine_epochs=12 if extended else 4
        self.check(config["weights"]=="imagenet" and config["warm_start_model"] is None and config["finalization_mode"]=="none","Budget training used historical initialization or finalization")
        self.check(config["checkpoint_metric"]=="lesion_operating" and config["selection_score"]=="direct" and config["minimum_operating_recall"]==.95,"Budget checkpoint criterion changed")
        self.check((config["head_epochs"],config["fine_tune_epochs"],config["steps_per_epoch"],config["batch_size"],config["gradient_accumulation_steps"])==(2,fine_epochs,1000,4,4),"Budget training configuration differs")
        self.binding(policy_path,config["sampling_policy_file_sha256"],"Budget policy input changed")
        for role,frame in expected.items():
            self.same_rows(pd.read_csv(run/f"{role}_split.csv",low_memory=False),frame,IDENTITY,f"Actual budget {role} identities",["source","image_id"])
        attempts=self.attempts(directory/"training.attempts.json")
        self.check(instant(plan_at)<=min(instant(x["started_at"]) for x in attempts),"Budget training preceded registration")
        selected=read(directory/"selection.json")["selected"]
        self.check(local(selected["checkpoint"]).parent==run,"Selected budget checkpoint escaped run")
        self.binding(local(selected["checkpoint"]),selected["sha256"],"Selected budget checkpoint changed")
        history=pd.read_csv(run/"training_history.csv")
        self.check(np.isfinite(history.val_operating_score).all(),"Nonfinite budget selection metric")
        winner=history.iloc[int(np.argmax(history.val_operating_score.to_numpy()))]
        self.check(winner.stage==selected["stage"] and int(winner.epoch)+1==selected["epoch_one_based"] and math.isclose(winner.val_operating_score,selected["score"],abs_tol=1e-12),"Budget checkpoint was not selected by frozen inner criterion")
        budgets=[]
        for stage,epochs in (("head",2),("finetune",fine_epochs)):
            budget=read(run/f"sampling_budget_{stage}.json");part=history.loc[history.stage.eq(stage)]
            self.check(len(part)==epochs and (budget["epochs"],budget["microbatches"],budget["image_draws"],budget["nominal_optimizer_updates"])==(epochs,epochs*1000,epochs*4000,epochs*250),f"Incomplete {stage} budget")
            self.check(0<=budget["optimizer_updates"]<=budget["nominal_optimizer_updates"] and budget["optimizer_update_shortfall"]==budget["nominal_optimizer_updates"]-budget["optimizer_updates"],"Invalid applied-update evidence")
            self.check(part.iloc[-1].consumed_train_microbatches==budget["microbatches"] and part.iloc[-1].applied_optimizer_updates==budget["optimizer_updates"],"Budget counters/history differ")
            budgets.append(budget)
        result={"run":run,"config":config,"selected":selected,"budgets":budgets,"attempts":attempts,"initialization":read(run/"model_initialization.json")}
        if directory!=(ORIGIN/"seed_42/control").resolve():
            callback=validate_callback_policy(read(run/"callback_policy.json"),fine_epochs)
            self.digest(run/"callback_policy.json")
            result["callback_policy"]=callback
        for path in [directory/"selection.json",directory/"training_complete.json",directory/"training.attempts.json",
            *[run/name for name in ("run_config.json","training_history.csv","model_initialization.json","metadata_schema.json",
                "sampling_budget_head.json","sampling_budget_finetune.json","sampling_exposure_consumed.json","train_split.csv","val_split.csv","test_split.csv")]]:
            self.digest(path)
        self.training_cache[directory]=result
        return result

    def sampling(self,seed,frame,weights,probabilities,training):
        short=read(self.output/"policies"/f"control_{seed}.json")
        long=read(self.output/"policies"/f"candidate_{seed}.json")
        arrays=validate_extension_policy(frame,weights,probabilities,short,long,seed)
        result={}
        for part,draws in arrays.items():
            rows=frame.iloc[draws];total=len(rows);counts=Counter(zip(rows.source,rows.target))
            self.check(int(rows.target.sum())==total//4,f"{part}: exact melanoma quota changed")
            for target,mass in ((0,total*3//4),(1,total//4)):
                sources=sorted(weights[str(target)])
                desired=quota([weights[str(target)][s] for s in sources],mass)
                for source,count in zip(sources,desired):self.check(counts[(source,target)]==count,f"{part}/{source}/{target}: quota differs")
        for arm in ("control","candidate"):
            draws=np.concatenate([arrays["head"],arrays["prefix"]]+([arrays["append"]] if arm=="candidate" else []))
            rows=frame.iloc[draws];exposure=read(training[arm]["run"]/"sampling_exposure_consumed.json")
            self.check(exposure["draws"]==len(draws)==(56000 if arm=="candidate" else 24000),"Actual consumed extension budget differs")
            self.check(Counter(zip(rows.source,rows.target))==Counter({(x["source"],x["target"]):x["draws"] for x in exposure["class_source"]}),"Actual consumed extension source/class counts differ")
            result[arm]={"draws":len(draws),"class_source":exposure["class_source"],"patient_units":exposure["patient_units"],"lesion_units":exposure["lesion_units"]}
        result["exact_original_prefix_preserved"]=True
        result["append_seed"]=seed+2000006
        return result

    def score_pair(self,seed,plan,training,report):
        pair=self.output/f"seed_{seed}";policy=read(pair/"frozen_operating_policy.json")
        self.check(policy["target"]==.975 and policy["scored_labels_used"] is False,"Budget calibration rule changed")
        self.binding(self.output/"data/calibration_manifest.csv",policy["calibration_manifest_sha256"],"Budget frozen calibration partition changed")
        self.check(policy["reused_control_scoring_predates_this_policy"]==(seed==42),"Budget cached-control chronology disclosure changed")
        for arm,tr in training.items():
            if seed==42 and arm=="control":
                old=read(local(tr["reuse_record"]["historical_frozen_policy"]["path"]))
                self.check(reused_control_chronology(old,read(tr["origin"]/"scoring/inference_complete.json"),policy,plan["preregistered_at"]),"Reused budget control chronology changed")
                continue
            binding=read(pair/arm/"scoring_policy_binding.json")
            self.binding(pair/"frozen_operating_policy.json",binding["policy_sha256"],"Budget scoring policy hash changed")
            calibration=self.attempts(pair/arm/"calibration.attempts.json");scoring=self.attempts(pair/arm/"scoring.attempts.json")
            self.check(freeze_chronology(policy,binding,max(x["finished_at"] for x in calibration if x.get("status")=="complete"),
                min(x["started_at"] for x in scoring)),"Budget calibration/freezing/scoring order invalid")
        calibration=pd.read_csv(pair/"calibration_scores.csv");scoring=pd.read_csv(pair/"scoring_scores.csv")
        self.check(not set(calibration.split_group_id)&set(scoring.split_group_id),"Budget calibration/scoring groups overlap")
        result={"thresholds":{},"calibration":{},"scoring":{}}
        for role,values in (("calibration",calibration),("scoring",scoring)):
            manifest=pd.read_csv(self.output/"data"/f"{'scored' if role=='scoring' else role}_manifest.csv",low_memory=False)
            self.same_rows(values,manifest[KEYS].drop_duplicates(),KEYS,"Budget exact scored lesion coverage")
            for arm in ARMS:
                threshold=threshold_for(calibration.target,calibration[arm],.975)
                self.check(threshold==policy["thresholds"][arm]==report["thresholds"][arm],"Budget threshold does not reproduce calibration-only rule")
                result["thresholds"][arm]=threshold
                point={"metrics":point_metrics(values.target,values[arm],threshold),
                    "by_source":{str(source):point_metrics(rows.target,rows[arm],threshold) for source,rows in values.groupby("source")}}
                self.compare(point,report[role][arm],f"Independent budget {role}/{arm} metrics")
                result[role][arm]=point
                if arm=="natural_reference":raw=pd.read_csv(self.output/"baseline/natural_canonical_scores.csv")
                else:
                    directory=training[arm]["origin"] if seed==42 and arm=="control" else pair/arm
                    raw,_=self.image_aggregation(directory/role,manifest,training[arm]["selected"]["sha256"],"scored" if role=="scoring" else role)
                merged=values.merge(raw[KEYS+["direct_probability"]],on=KEYS,validate="one_to_one")
                self.check(len(merged)==len(values) and np.array_equal(merged[arm],merged.direct_probability),"Budget scores differ from bound canonical predictions")
        decisions=pd.read_csv(pair/"scored_decisions.csv")
        for arm in ARMS:
            actual=ordered(decisions.loc[decisions.arm.eq(arm)]);expected=ordered(scoring)
            self.same_rows(actual,expected,KEYS,"Budget decision identities differ")
            self.check(np.array_equal(actual.prediction,expected[arm].ge(result["thresholds"][arm]).astype(int)),"Budget frozen decisions differ")
        comparisons={reference:operating_gates(result["scoring"]["candidate"],result["scoring"][reference]) for reference in ("control","natural_reference")}
        self.compare(comparisons,report["comparisons"],"Independent budget primary/source gates")
        result["comparisons"]=comparisons;result["pilot_success"]=all(x["passed"] for x in comparisons.values())
        self.check(result["pilot_success"]==report["pilot_success"],"Budget primary decision differs")
        bootstrap=report["bootstrap"]
        self.check(bootstrap["seed"]==20261104 and bootstrap["requested_replicates"]==2000 and bootstrap["conditional_on_fitted_models"] is True,"Budget uncertainty settings changed")
        self.check("calibration and scoring groups resampled separately" in bootstrap["method"] and "thresholds refitted at 97.5%" in bootstrap["method"],"Budget uncertainty method changed")
        result["bootstrap_intervals_independently_rerun"]=False
        return result

    def seed(self,seed,plan,frame,weights,probabilities,expected_splits):
        pair=self.output/f"seed_{seed}";report=read(pair/"report.json")
        training={arm:self.reused_control(pair,expected_splits,plan) if seed==42 and arm=="control" else
            self.training(pair/arm,expected_splits,plan["preregistered_at"],self.output/"policies"/f"{arm}_{seed}.json") for arm in ("control","candidate")}
        initial=read(pair/"matched_initialization.json")
        self.check(training["control"]["initialization"]==training["candidate"]["initialization"]==initial["initialization"],"Budget matched initialization differs")
        self.check(read(training["control"]["run"]/"metadata_schema.json")==read(training["candidate"]["run"]/"metadata_schema.json"),"Budget matched metadata schema differs")
        allowed={"manifest","fold_assignments","output_root","sampling_policy_file","sampling_policy_file_sha256","resume_run_dir","fine_tune_epochs"}
        recipes=[{k:v for k,v in training[arm]["config"].items() if k not in allowed} for arm in ("control","candidate")]
        self.check(recipes[0]==recipes[1],"Budget comparison changed an unplanned training factor")
        for arm,tr in training.items():
            self.check(tr["config"]["seed"]==seed,"Budget seed differs")
            if not (seed==42 and arm=="control"):
                self.check(self.first_completed_at<=min(instant(x["started_at"]) for x in tr["attempts"]),"Fallback training preceded the failed first study's completion")
            self.check(read(self.output/"policies"/f"{arm}_{seed}.json")["metadata_age_median"]==read(tr["run"]/"metadata_schema.json")["age_median"],"Budget preprocessing metadata differs")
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
            result["pilot_success"]=False;result["comparisons"]={}
        else:
            for arm in ("candidate",) if seed==42 else ("control","candidate"):
                attempts=self.attempts(pair/arm/"calibration.attempts.json")
                self.check(instant(gate["evaluated_at"])<=min(instant(x["started_at"]) for x in attempts),"Fresh calibration preceded inner gate")
            result.update(self.score_pair(seed,plan,training,report))
        return result

    def program(self,plan):
        self.binding(INTENT,INTENT_SHA,"Prospective finite-program intent changed")
        intent=read(INTENT)
        self.binding(FIRST/"experiment_plan.json",FIRST_PLAN_SHA,"First hypothesis plan changed")
        self.check(intent["first_plan_sha256"]==FIRST_PLAN_SHA and intent["maximum_new_training_runs_across_program"]==6,"Program hypothesis/run limit changed")
        self.check(local(intent["first_study"])==FIRST.resolve() and local(intent["second_study"])==self.output,"Program study identities changed")
        self.compare({"head_epochs":2,"fine_epochs":12,"microbatches_per_epoch":1000,"physical_batch":4,"accumulation":4,
            "total_image_draws":56000,"nominal_optimizer_updates":3500},intent["second_budget"],"Prospective extended budget")
        first_report=read(FIRST/"seed_42/report.json")
        self.check(fallback_trigger(first_report),"Fallback launched despite first pilot success")
        first_complete=read(FIRST/"study_complete.json");first_result=read(FIRST/"study_result.json")
        self.check(first_result["completed_seeds"]==[42] and first_result["unattempted_seeds"]==[137,314],"First failed pilot unexpectedly repeated")
        self.first_completed_at=instant(first_complete["completed_at"])
        first_calibration=self.attempts(FIRST/"seed_42/candidate/calibration.attempts.json")
        self.check(instant(intent["frozen_at"])<min(instant(x["started_at"]) for x in first_calibration),"Fallback hypothesis was declared after first outer evaluation started")
        self.check(instant(plan["preregistered_at"])<min(instant(x["started_at"]) for x in first_calibration),"Detailed fallback plan was frozen after first outer evaluation started")
        verification=read(FIRST/"final_verification.json")
        self.check(verification["status"]=="passed" and verification["issues"]==[],"First study lacks successful integrity verification")
        for path in (FIRST/"study_complete.json",FIRST/"study_result.json",FIRST/"seed_42/report.json"):
            recorded={local(name):sha for name,sha in verification["checked_sha256"].items()}
            self.check(path.resolve() in recorded,"First outcome lacks a verified binding")
            if path.resolve() in recorded:self.binding(path,recorded[path.resolve()],"Verified first outcome changed")
        self.digest(FIRST/"final_verification.json")
        activation_path=self.output/"fallback_activation.json";activation=read(activation_path);self.digest(activation_path)
        self.check(activation["program_intent_sha256"]==INTENT_SHA and activation["first_plan_sha256"]==FIRST_PLAN_SHA and
            activation["first_pilot_success"] is False and local(activation["first_study"])==FIRST.resolve(),"Fallback activation changed its authorized trigger")
        for path,key in ((FIRST/"study_complete.json","first_study_complete_sha256"),
                (FIRST/"seed_42/pair_complete.json","first_pair_complete_sha256"),
                (FIRST/"seed_42/report.json","first_report_sha256"),
                (FIRST/"final_verification.json","first_final_verification_sha256")):
            self.binding(path,activation[key],"Fallback activation input changed")
        activated_at=instant(activation["activated_at"])
        self.check(self.first_completed_at<=activated_at and instant(verification["verified_at"])<=activated_at,"Fallback activated before prerequisite completion/verification")
        self.first_completed_at=activated_at
        return {"intent_sha256":INTENT_SHA,"first_pilot_failed":True,"declared_before_first_calibration":True,
            "maximum_new_training_runs":6,"activated_at":activation["activated_at"]}

    def software_evidence(self):
        super().software_evidence()
        path=self.output/"software_verification.json"
        if path.exists():
            for name,sha in read(path).get("reporting_source_sha256",{}).items():
                self.binding(ROOT/name,sha,f"Checked budget reporting source changed: {name}")
        for name in ("verify_controlled_error_study.py","verify_source_allocation_study.py"):
            self.digest(ROOT/name)

    def run(self):
        if not (self.output/"study_complete.json").exists():raise ValueError("Budget-extension study is not complete.")
        for path in sorted(self.output.rglob("*_complete.json")):self.marker(path)
        plan=self.frozen_plan(self.output,"experiment_plan.json")
        program=self.program(plan)
        self.check(plan["pilot_seed"]==42 and plan["conditional_repeat_seeds"]==[137,314] and plan["maximum_new_training_runs"]==5,"Budget trial exceeds fixed candidate/seed count")
        self.check(plan["test_inference"] is False and plan["independent_confirmation_eligible"] is False and plan["automatic_promotion"] is False,"Budget study exceeds development-only scope")
        for name,expected in PINS.items():self.binding(self.output/"data"/name,expected,f"Budget pinned partition changed: {name}")
        base=pd.read_csv(self.output/"data/base_training_manifest.csv",low_memory=False)
        fitting=base.loc[base.study_role.eq("fit")].copy();test=base.loc[base.original_fold.eq(0)].copy()
        selection=pd.read_csv(self.output/"data/model_selection_manifest.csv",low_memory=False)
        calibration=pd.read_csv(self.output/"data/calibration_manifest.csv",low_memory=False)
        scored=pd.read_csv(self.output/"data/scored_manifest.csv",low_memory=False)
        frame,_,all_weights,all_probabilities=recompute_allocation(fitting)
        weights,probabilities=all_weights["control"],all_probabilities["control"]
        self.compare({"control":weights,"candidate":weights},plan["source_weights"],"Budget training distribution differs from original control")
        roles=[fitting,selection,calibration,scored,test]
        for i,a in enumerate(roles):
            for b in roles[:i]:
                for key in ("split_group_id","lesion_id","sha256","image_id"):
                    self.check(not set(a[key])&set(b[key]),f"Budget partition overlap: {key}")
                def patients(rows):return {(str(s),str(p).strip()) for s,p in zip(rows.source,rows.patient_id)
                    if not pd.isna(p) and str(p).strip().lower() not in {"","nan","none","null","unknown"}}
                self.check(not patients(a)&patients(b),"Budget known patients cross roles")
        self.check(read(self.output/"baseline/baseline_verification.json")["checkpoint_sha256"]==NATURAL_SHA,"Budget natural reference lineage changed")
        self.binding(self.output/"baseline/natural_canonical_scores.csv",self.digest(ORIGIN/"baseline/natural_canonical_scores.csv"),"Budget natural cache changed")
        self.binding(ROOT/"artifacts/natural_lesion_20261006/training/run_20261006_174318/best_finetune_model.keras",NATURAL_SHA,"Natural reference checkpoint changed")
        completed=read(self.output/"study_result.json");seeds=[int(x) for x in completed["completed_seeds"]]
        self.check(seeds in ([42],[42,137,314]),"Invalid completed budget seed set")
        results={str(seed):self.seed(seed,plan,frame,weights,probabilities,{"train":fitting,"val":selection,"test":test}) for seed in seeds}
        authorized=results["42"]["pilot_success"]
        self.check(seeds==([42,137,314] if authorized else [42]),"Budget repeat rule violated")
        self.check(completed["unattempted_seeds"]==([] if authorized else [137,314]),"Budget unattempted-seed disclosure differs")
        unscored=[seed for seed in seeds if results[str(seed)]["outer_evaluation_skipped"]]
        self.check(completed["unscored_seeds"]==unscored,"Inner-rejected/unscored seed disclosure differs")
        if not authorized:
            self.check(completed["decision"].get("accepted") is False,"Failed budget pilot accepted")
            self.check(not (self.output/"seed_137").exists() and not (self.output/"seed_314").exists(),"Budget repeats launched after failed pilot")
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
            self.check(completed["decision"]["robust_development_success"]==all(x["passed"] for x in comparisons.values()),"Budget robust decision differs")
        new_runs=list(FIRST.glob("seed_*/*/training/run_*"))+list(self.output.glob("seed_*/*/training/run_*"))
        self.check(len(new_runs)==(6 if authorized else 2) and len(new_runs)<=6,"Finite program new-run count changed")
        self.check(completed["independent_confirmation"] is False and completed["automatic_promotion"] is False,"Budget study promoted unsupported claims")
        self.software_evidence()
        return {"program":program,"completed_seeds":seeds,"unscored_seeds":unscored,"new_training_runs_across_program":len(new_runs),
            "seeds":results,"repeats_authorized_by_recomputed_primary_gates":authorized}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args();verifier=BudgetVerifier(args.output)
    if not (verifier.output/"study_complete.json").exists():raise SystemExit("Budget study incomplete; no final verification written.")
    result={}
    try:result=verifier.run()
    except Exception as error:verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at":datetime.now(timezone.utc).isoformat(),"status":"passed" if not verifier.issues else "failed",
        "scope":"Independent finite-program, exact-prefix, budget, callback, eligibility, chronology and point metric verification; no original image reads or model inference.",
        "checks_performed":verifier.checks,"completion_markers_checked":len(verifier.markers),"artifact_hashes_checked":len(verifier.hashes),
        "checked_sha256":{str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):sha for path,sha in sorted(verifier.hashes.items())},"issues":verifier.issues,
        "limitations":["The matched short control is historical, and development cohorts have already been inspected; this is not independent clinical confirmation.",
            "A longer budget also increases inner checkpoint selection opportunities; selection-only gating does not eliminate that uncertainty.",
            "Bootstrap configuration/bindings checked; intervals not independently rerun. Training gradients and decoder outputs not replayed.",
            "Missing patient identities and recorded lesion proxies prevent complete independence claims."]})
    (verifier.output/"final_verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({key:result[key] for key in ("status","checks_performed","completion_markers_checked","artifact_hashes_checked","issues")},indent=2))
    if verifier.issues:raise SystemExit(1)


if __name__=="__main__":main()

