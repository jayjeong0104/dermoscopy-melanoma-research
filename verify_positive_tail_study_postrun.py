"""Independently verify the bounded positive-tail group-emphasis study.

Reads saved metadata, checkpoints and predictions; never original images or GPU.
Production sampler/training/evaluation modules are deliberately not imported.
Post-run correction: only the plan fingerprint uses the producer's default JSON
separators. Compact policy/data hashes and every evaluation rule remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from datetime import datetime,timezone
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from verify_source_allocation_study import (SourceVerifier, ROOT, ORIGIN, META, PINS, NATURAL_SHA,
    ARMS, KEYS, IDENTITY, read, local, instant, ordered, object_sha, recompute_allocation,
    scheduled_indices, quota, threshold_for, point_metrics, operating_gates,expected_mass_summary,
    freeze_chronology, reused_control_chronology)

DEFAULT=ROOT/"artifacts/positive_tail_20261106"


def plan_fingerprint(value):
    """Match the frozen producer; keep object_sha for compact policy/data hashes."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
def selection_gate(control,candidate):
    return (math.isfinite(control["score"]) and math.isfinite(candidate["score"]) and
        candidate["score"]>control["score"])


def reconstruct_tail(fitting,oof):
    """Independent positive-ID loss, patient-group weighting and image masses."""
    frame,_,allocations,masses=recompute_allocation(fitting)
    identity=["source","lesion_id","split_group_id","target","diagnosis","diagnosis_label_available"]
    required=set(identity+["direct_probability","oof_fold","study_role"])
    if not required<=set(oof) or oof.duplicated(["source","lesion_id"]).any():
        raise ValueError("Missing or duplicated fitting-only OOF identities.")
    pd.testing.assert_frame_equal(ordered(oof[identity]),ordered(frame[identity].drop_duplicates()),check_dtype=False)
    if not oof.study_role.eq("audit_oof").all() or set(oof.oof_fold)!={0,1}:
        raise ValueError("OOF input is not fitting-only held-out predictions.")
    if not oof.groupby(["source","split_group_id"]).oof_fold.nunique().eq(1).all():
        raise ValueError("A positive group crosses OOF folds.")
    score=oof.direct_probability.to_numpy(float)
    if not np.isfinite(score).all() or ((score<0)|(score>1)).any():raise ValueError("Invalid OOF probabilities.")
    if (frame.groupby(["source","split_group_id"]).patient_unit.nunique().ne(1).any() or
            frame.groupby("patient_unit").split_group_id.nunique().ne(1).any()):
        raise ValueError("Patient-unit and split-group identities are not bijective.")
    positives=oof.loc[oof.target.eq(1)].copy()
    positives["positive_bce"]=-np.log(np.clip(positives.direct_probability.to_numpy(float),1e-7,1.-1e-7))
    groups=positives.groupby(["source","oof_fold","split_group_id"],as_index=False).agg(
        hardness=("positive_bce","mean"),positive_ids=("lesion_id","size"))
    groups["group_weight"]=1
    for _,part in groups.groupby(["source","oof_fold"]):
        ranked=part.sort_values(["hardness","split_group_id"],ascending=[False,True],kind="stable")
        groups.loc[ranked.head(int(math.floor(.2*len(part)))).index,"group_weight"]=2
    groups=groups.sort_values(["source","split_group_id"]).reset_index(drop=True)
    lookup={(str(r.source),str(r.split_group_id)):float(r.group_weight) for r in groups.itertuples()}
    control=masses["control"];candidate=control.copy()
    for source,rows in frame.loc[frame.target.eq(1)].groupby("source"):
        selected=groups.loc[groups.source.eq(source)]
        normalizer=float(selected.group_weight.mean())
        candidate[rows.index]=control[rows.index]*np.array([lookup[(str(source),str(g))] for g in rows.split_group_id])/normalizer
    if not np.array_equal(candidate[frame.target.eq(0)],control[frame.target.eq(0)]):raise ValueError("Negative expected mass changed.")
    if not np.isclose(candidate.sum(),1.,atol=1e-12) or np.max(candidate/control)>2.+1e-12:
        raise ValueError("Positive expected group probability exceeds its bound.")
    return frame,groups,allocations["control"],{"control":control,"candidate":candidate}


def positive_schedule(frame,control_probability,candidate_probability,weights,seed,total):
    original=scheduled_indices(frame,control_probability,weights,seed,total)
    candidate=scheduled_indices(frame,candidate_probability,weights,seed,total)
    return original,candidate


def validate_positive_policy(frame,groups,weights,probabilities,control,candidate,seed):
    records=groups[["source","split_group_id","group_weight"]].to_dict("records")
    if control["version"]!=1 or control["kind"]!="source_class_patient_lesion_photo":raise ValueError("Unplanned control sampler.")
    if candidate["version"]!=4 or candidate["kind"]!="positive_tail_group_v1":raise ValueError("Unplanned positive-tail sampler.")
    if candidate["base_policy_content_sha256"]!=control["content_sha256"] or candidate["draw_coupling"]!="common_random_numbers_original_v1":
        raise ValueError("Positive-tail original policy or common random number coupling changed.")
    if candidate["positive_group_weights"]!=records or candidate["positive_group_weights_sha256"]!=object_sha(records):
        raise ValueError("Positive groups differ from independently ranked OOF evidence.")
    if candidate["metadata_age_median"]!=control["metadata_age_median"]:raise ValueError("Metadata preprocessing changed.")
    arrays={"control":{},"candidate":{}}
    for arm,policy in (("control",control),("candidate",candidate)):
        if policy["positive_fraction"]!=.25 or policy["source_probabilities_given_class"]!=weights:
            raise ValueError("Source/class quotas changed.")
        if policy["content_sha256"]!=object_sha({k:v for k,v in policy.items() if k!="content_sha256"}):raise ValueError("Policy content hash changed.")
        if policy["metadata_sha256"]!=object_sha(frame[list(META)].to_dict("records")):raise ValueError("Policy fitting metadata changed.")
        if [(x["source"],x["image_id"]) for x in policy["images"]]!=list(zip(frame.source,frame.image_id)):
            raise ValueError("Policy image identities changed.")
        if not np.allclose([x["expected_probability"] for x in policy["images"]],probabilities[arm],rtol=0,atol=1e-15):
            raise ValueError("Policy conditional image probabilities changed.")
        if set(policy["stages"])!={"head","finetune"}:raise ValueError("Unplanned training stage.")
    for stage,epochs,stage_seed in (("head",2,seed),("finetune",4,seed+1000003)):
        original,changed=positive_schedule(frame,probabilities["control"],probabilities["candidate"],weights,stage_seed,epochs*4000)
        negative_positions=np.flatnonzero(frame.target.to_numpy()[original]==0)
        for arm,expected in (("control",original),("candidate",changed)):
            spec=(control if arm=="control" else candidate)["stages"][stage]
            if (spec["epochs"],spec["steps_per_epoch"],spec["batch_size"],spec["seed"])!=(epochs,1000,4,stage_seed):
                raise ValueError("Positive-tail training budget changed.")
            actual=np.asarray(spec["draw_indices"],dtype=int)
            if not np.array_equal(actual,expected):raise ValueError("Positive-tail draw order differs from its fixed algorithm.")
            arrays[arm][stage]=actual
        spec=candidate["stages"][stage]
        if (spec["original_negative_indices_sha256"]!=object_sha(original[negative_positions].tolist()) or
                spec["original_negative_positions_sha256"]!=object_sha(negative_positions.tolist())):
            raise ValueError("Negative draw identity changed.")
        if not np.array_equal(changed[negative_positions],original[negative_positions]):raise ValueError("Negative draws changed.")
        if not np.array_equal(frame.target.to_numpy()[original],frame.target.to_numpy()[changed]) or not np.array_equal(frame.source.to_numpy()[original],frame.source.to_numpy()[changed]):
            raise ValueError("Source/class positions changed.")
    return arrays


def unit_exposure(frame,probability,draws):
    counts=np.bincount(draws,minlength=len(frame));data=frame.assign(expected=probability,draws=counts)
    result={}
    for label,keys in (("patient_units",["patient_unit"]),("lesion_units",["source","lesion_id"])):
        grouped=data.groupby(keys)[["expected","draws"]].sum()
        result[label]={"units":len(grouped),"visited":int(grouped.draws.gt(0).sum()),
            "effective_units_expected":float(1./np.square(grouped.expected).sum()),
            "maximum_unit_probability":float(grouped.expected.max()),"minimum_unit_probability":float(grouped.expected.min()),
            "maximum_unit_draws":int(grouped.draws.max())}
    return result


class PositiveTailVerifier(SourceVerifier):
    def __init__(self,output=DEFAULT):
        super().__init__(output)
        self.training_cache={}

    def compare(self,actual,expected,label):
        if isinstance(actual,list):
            if self.check(isinstance(expected,list) and len(actual)==len(expected),label+": list coverage differs"):
                for index,(a,b) in enumerate(zip(actual,expected)):self.compare(a,b,f"{label}[{index}]")
        else:super().compare(actual,expected,label)

    def training(self,directory,expected,plan_at,policy_path):
        directory=Path(directory).resolve()
        if directory not in self.training_cache:
            self.training_cache[directory]=SourceVerifier.training(self,directory,expected,plan_at,policy_path)
        return self.training_cache[directory]

    def positive_audit(self,fitting):
        directory=self.output/"audit";report=read(directory/"audit.json")
        marker=read(directory/"audit_complete.json");self.marker(directory/"audit_complete.json")
        self.check(report["training_only"] is True and report["scored_or_calibration_data_used"] is False,
            "Positive-tail audit uses nonfitting outcomes")
        self.check(marker["training_launched"] is False and marker["input_images_read"] is False and
            marker["model_outputs_read"] is True and marker["historical_fitting_oof_predictions_read"] is True and
            marker["selection_calibration_or_scoring_predictions_read"] is False and
            report["selection_calibration_or_scoring_predictions_read"] is False,"Positive-tail audit exceeded its input scope")
        self.check(report["input"]["sha256"]==PINS["base_training_manifest.csv"] and
            report["input"]["non_fitting_rows_used_for_statistics"] is False,"Positive-tail audit changed the pinned fitting source")
        self.compare({"epsilon":1e-7,"fraction":.2,"selected_weight":2,"other_weight":1,"negative_weight":1,
            "coverage_is_descriptive_not_a_performance_gate":True},report["rule"],"Positive-tail fixed weighting rule")
        self.check(bool(report["guards"]) and all(x is True for x in report["guards"].values()),"Positive-tail audit guard failed")
        self.check(marker["inputs_sha256"]==report["inputs_sha256"],"Positive-tail audit input bindings differ")
        for name,sha in report["inputs_sha256"].items():
            path=local(name)
            self.check(path in {(ORIGIN/"data/base_training_manifest.csv").resolve(),(ORIGIN/"final_verification.json").resolve()} or path.is_relative_to((ORIGIN/"audit").resolve()),
                "Positive-tail audit input escapes the original fitting-only evidence")
            self.binding(path,sha,"Positive-tail audit input changed")
        for name,sha in report["code"].items():self.binding(ROOT/name,sha,"Positive-tail audit code changed")
        prior_verification=read(ORIGIN/"final_verification.json")
        self.check(prior_verification["status"]=="passed" and prior_verification["issues"]==[],"Original OOF reference was not verified")
        historical=SourceVerifier(ORIGIN)
        historical.marker(ORIGIN/"audit/audit_complete.json")
        previous,_=historical.audit(fitting)
        self.issues.extend(historical.issues);self.checks+=historical.checks
        self.hashes.update(historical.hashes);self.markers.update(historical.markers)
        for fold in (0,1):
            pieces={role:pd.read_csv(ORIGIN/f"audit/fold_{fold}/{role}_manifest.csv",low_memory=False)
                for role in ("train","selection","oof")}
            for i,a in enumerate(pieces.values()):
                for b in list(pieces.values())[:i]:
                    def patients(rows):return {(str(s),str(p).strip()) for s,p in zip(rows.source,rows.patient_id)
                        if not pd.isna(p) and str(p).strip().lower() not in {"","none","nan","null","unknown"}}
                    self.check(not patients(a)&patients(b),"Positive-tail OOF known patient crosses training/evaluation roles")
        oof=pd.read_csv(ORIGIN/"audit/oof_predictions.csv")
        frame,groups,weights,probabilities=reconstruct_tail(fitting,oof)
        self.check(report["fitting_metadata_sha256"]==object_sha(frame[list(META)].to_dict("records")),"Positive-tail fitting metadata hash differs")
        stored=pd.read_csv(directory/"positive_group_weights.csv")
        columns=["source","split_group_id","group_weight"]
        self.same_rows(stored,groups,columns,"Positive groups independently reproduced",["source","split_group_id"])
        renamed=stored.rename(columns={"mean_positive_bce":"hardness","positive_lesion_count":"positive_ids"})
        for field in ("oof_fold","hardness","positive_ids"):
            self.same_rows(renamed,groups,["source","split_group_id",field],"Positive group audit statistics",["source","split_group_id"])
        self.check(np.array_equal(stored.selected,stored.group_weight.eq(2)),"Positive selection indicator differs")
        if "weight" in stored:self.check(np.array_equal(stored.weight,stored.group_weight),"Group weight alias differs")
        minimal=groups[["source","split_group_id","group_weight"]].to_dict("records")
        self.check(report["positive_group_weights_content_sha256"]==object_sha(minimal),"Audit embedded group-weight hash differs")
        self.compare(weights,report["control_source_weights"],"Audit control source mass")
        self.compare(weights,report["candidate_source_weights"],"Audit candidate source mass")
        for arm in ("control","candidate"):self.compare(weights,read(directory/f"{arm}_source_weights.json"),"Saved source mass")
        oof=oof.assign(false_negative=oof.target.eq(1)&oof.direct_probability.lt(oof.audit_threshold),
            false_positive=oof.target.eq(0)&oof.direct_probability.ge(oof.audit_threshold))
        positives=oof.loc[oof.target.eq(1)].merge(groups[["source","split_group_id","group_weight"]],on=["source","split_group_id"],validate="many_to_one")
        positives["selected"]=positives.group_weight.eq(2)
        self.compare({"recorded_ids":len(oof),"positive_ids":len(positives),"false_negative_ids":int(oof.false_negative.sum()),
            "false_positive_ids":int(oof.false_positive.sum()),"selected_false_negative_ids":int(positives.loc[positives.selected].false_negative.sum()),
            "new_thresholds_fitted":False},report["oof_summary"],"Independent fitting-only OOF error summary")
        coverage=[]
        for (source,fold),part in positives.groupby(["source","oof_fold"]):
            selected=part.loc[part.selected]
            coverage.append({"source":source,"oof_fold":int(fold),"positive_groups":part.split_group_id.nunique(),
                "selected_groups":selected.split_group_id.nunique(),"positive_recorded_ids":len(part),"selected_positive_recorded_ids":len(selected),
                "false_negative_ids":int(part.false_negative.sum()),"selected_false_negative_ids":int(selected.false_negative.sum()),
                "groups_with_missed_melanoma":part.loc[part.false_negative].split_group_id.nunique(),
                "selected_groups_with_missed_melanoma":selected.loc[selected.false_negative].split_group_id.nunique()})
        self.compare(coverage,report["selection_coverage"],"Independent positive group/error coverage")
        errors=positives.groupby(["source","oof_fold","split_group_id"],as_index=False).agg(
            positive_recorded_ids=("lesion_id","size"),false_negative_ids=("false_negative","sum"),selected=("selected","first"))
        self.same_rows(errors,pd.DataFrame(report["positive_misses_by_group"]),list(errors),"Independent positive misses by group")
        expected=frame.assign(control_probability=probabilities["control"],candidate_probability=probabilities["candidate"])
        group_mass=expected.loc[expected.target.eq(1)].groupby(["source","split_group_id"],as_index=False)[["control_probability","candidate_probability"]].sum()
        group_mass["expected_multiplier"]=group_mass.candidate_probability/group_mass.control_probability
        all_draws={"control":[],"candidate":[]}
        for stage,total,seed in (("head",8000,42),("finetune",16000,1000045)):
            original,candidate=positive_schedule(frame,probabilities["control"],probabilities["candidate"],weights,seed,total)
            negative=frame.target.to_numpy()[original]==0
            preserved={"source_positions_identical":bool(np.array_equal(frame.source.to_numpy()[original],frame.source.to_numpy()[candidate])),
                "class_positions_identical":bool(np.array_equal(frame.target.to_numpy()[original],frame.target.to_numpy()[candidate])),
                "negative_positions_and_indices_identical":bool(np.array_equal(original[negative],candidate[negative])),
                "negative_draws":int(negative.sum()),"positive_draws":int((~negative).sum()),
                "control_negative_indices_sha256":object_sha(original[negative].tolist()),"candidate_negative_indices_sha256":object_sha(candidate[negative].tolist())}
            self.compare(preserved,report["schedule_preservation"][stage],"Independent audit draw preservation")
            for arm,draws in (("control",original),("candidate",candidate)):
                all_draws[arm].append(draws)
                counts=frame.iloc[draws].groupby(["source","target"]).size().rename("draws").reset_index().to_dict("records")
                self.compare(counts,report["planned_stage_quotas"][stage][arm],"Independent audit stage source/class quotas")
        for arm,arrays in all_draws.items():
            counts=np.bincount(np.concatenate(arrays),minlength=len(frame))
            counted=frame.assign(draws=counts).loc[frame.target.eq(1)].groupby(["source","split_group_id"]).draws.sum()
            group_mass=group_mass.merge(counted.rename(arm+"_realized_draws"),on=["source","split_group_id"],validate="one_to_one")
            self.compare(unit_exposure(frame,probabilities[arm],np.concatenate(arrays)),report["planned_schedule_exposure"][arm],"Independent planned group concentration")
        group_mass["realized_draw_ratio"]=[float(b/a) if a else None for a,b in zip(group_mass.control_realized_draws,group_mass.candidate_realized_draws)]
        self.same_rows(group_mass,pd.DataFrame(report["expected_group_exposure"]),list(group_mass),"Independent expected/realized positive group exposure")
        concentration=expected_mass_summary(frame,probabilities)
        self.compare(concentration,report["expected_mass_summaries"],"Independent exposure concentration")
        self.groups=groups
        summary={"positive_ids":int(groups.positive_ids.sum()),"positive_groups":len(groups),
            "weighted_positive_groups":int(groups.group_weight.eq(2).sum()),"source_fold_groups":[]}
        for (source,fold),part in groups.groupby(["source","oof_fold"]):
            summary["source_fold_groups"].append({"source":source,"oof_fold":int(fold),"positive_groups":len(part),
                "selected_groups":int(part.group_weight.eq(2).sum()),"positive_ids":int(part.positive_ids.sum())})
        summary.update(completed_at_utc=report["completed_at_utc"],historical_oof_verified=True,
            maximum_expected_image_multiplier=float(np.max(probabilities["candidate"]/probabilities["control"])),
            realized_group_draw_ratio_bounded=False,maximum_planned_realized_group_draw_ratio=float(group_mass.realized_draw_ratio.max()),
            selected_positive_ids=int(positives.selected.sum()),selected_false_negative_ids=int(positives.loc[positives.selected].false_negative.sum()),
            false_negative_ids=int(positives.false_negative.sum()),
            positive_effective_patient_units={arm:concentration["by_class"]["1"]["patient_units"][arm]["effective_units_conditional"] for arm in ("control","candidate")})
        return summary,frame,weights,probabilities

    def sampling(self,seed,frame,weights,probabilities,training):
        control=read(self.output/"policies"/f"control_{seed}.json")
        candidate=read(self.output/"policies"/f"candidate_{seed}.json")
        arrays=validate_positive_policy(frame,self.groups,weights,probabilities,control,candidate,seed)
        result={"negative_positions_and_draws_identical":True,"source_class_positions_identical":True,
            "maximum_expected_image_multiplier":float(np.max(probabilities["candidate"]/probabilities["control"])),
            "realized_group_draw_ratio_bounded":False}
        for arm in ("control","candidate"):
            draws=np.concatenate(list(arrays[arm].values()));rows=frame.iloc[draws]
            exposure=read(training[arm]["run"]/"sampling_exposure_consumed.json")
            counts=Counter(zip(rows.source,rows.target))
            self.check(exposure["draws"]==len(draws)==24000,"Positive-tail consumed draw budget differs")
            self.check(exposure["status"]=="consumed_completed_epochs","Positive-tail exposure is not a consumed record")
            self.check(counts==Counter({(x["source"],x["target"]):x["draws"] for x in exposure["class_source"]}),"Positive-tail consumed source/class counts differ")
            self.compare(unit_exposure(frame,probabilities[arm],draws),exposure,"Independent consumed patient/lesion concentration")
            for stage,stage_draws in arrays[arm].items():
                stage_rows=frame.iloc[stage_draws];n=len(stage_draws)
                stage_counts=Counter(zip(stage_rows.source,stage_rows.target))
                for target,mass in ((0,3*n//4),(1,n//4)):
                    sources=sorted(weights[str(target)])
                    desired=quota([weights[str(target)][source] for source in sources],mass)
                    for source,count in zip(sources,desired):
                        self.check(stage_counts[(source,target)]==count,"Positive-tail exact stage quota differs")
            result[arm]={"draws":len(draws),"class_source":exposure["class_source"],
                "patient_units":exposure["patient_units"],"lesion_units":exposure["lesion_units"]}
        return result

    def score_pair(self,seed,plan,training,report):
        pair=self.output/f"seed_{seed}";policy=read(pair/"frozen_operating_policy.json")
        self.check(policy["target"]==.975 and policy["scored_labels_used"] is False,"Positive-tail calibration rule changed")
        self.binding(self.output/"data/calibration_manifest.csv",policy["calibration_manifest_sha256"],"Positive-tail frozen calibration partition changed")
        self.check(policy["reused_control_scoring_predates_this_policy"]==(seed==42),"Positive-tail cached-control chronology disclosure changed")
        for arm,tr in training.items():
            if seed==42 and arm=="control":
                old=read(local(tr["reuse_record"]["historical_frozen_policy"]["path"]))
                self.check(reused_control_chronology(old,read(tr["origin"]/"scoring/inference_complete.json"),policy,plan["preregistered_at"]),"Reused budget control chronology changed")
                continue
            binding=read(pair/arm/"scoring_policy_binding.json")
            self.binding(pair/"frozen_operating_policy.json",binding["policy_sha256"],"Positive-tail scoring policy hash changed")
            calibration=self.attempts(pair/arm/"calibration.attempts.json");scoring=self.attempts(pair/arm/"scoring.attempts.json")
            self.check(freeze_chronology(policy,binding,max(x["finished_at"] for x in calibration if x.get("status")=="complete"),
                min(x["started_at"] for x in scoring)),"Positive-tail calibration/freezing/scoring order invalid")
        calibration=pd.read_csv(pair/"calibration_scores.csv");scoring=pd.read_csv(pair/"scoring_scores.csv")
        self.check(not set(calibration.split_group_id)&set(scoring.split_group_id),"Positive-tail calibration/scoring groups overlap")
        result={"thresholds":{},"calibration":{},"scoring":{}}
        for role,values in (("calibration",calibration),("scoring",scoring)):
            manifest=pd.read_csv(self.output/"data"/f"{'scored' if role=='scoring' else role}_manifest.csv",low_memory=False)
            self.same_rows(values,manifest[KEYS].drop_duplicates(),KEYS,"Positive-tail exact scored lesion coverage")
            for arm in ARMS:
                threshold=threshold_for(calibration.target,calibration[arm],.975)
                self.check(threshold==policy["thresholds"][arm]==report["thresholds"][arm],"Positive-tail threshold does not reproduce calibration-only rule")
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
                self.check(len(merged)==len(values) and np.array_equal(merged[arm],merged.direct_probability),"Positive-tail scores differ from bound canonical predictions")
        decisions=pd.read_csv(pair/"scored_decisions.csv")
        for arm in ARMS:
            actual=ordered(decisions.loc[decisions.arm.eq(arm)]);expected=ordered(scoring)
            self.same_rows(actual,expected,KEYS,"Positive-tail decision identities differ")
            self.check(np.array_equal(actual.prediction,expected[arm].ge(result["thresholds"][arm]).astype(int)),"Positive-tail frozen decisions differ")
        comparisons={reference:operating_gates(result["scoring"]["candidate"],result["scoring"][reference]) for reference in ("control","natural_reference")}
        self.compare(comparisons,report["comparisons"],"Independent budget primary/source gates")
        result["comparisons"]=comparisons;result["pilot_success"]=all(x["passed"] for x in comparisons.values())
        self.check(result["pilot_success"]==report["pilot_success"],"Positive-tail primary decision differs")
        bootstrap=report["bootstrap"]
        self.check(bootstrap["seed"]==20261104 and bootstrap["requested_replicates"]==2000 and bootstrap["conditional_on_fitted_models"] is True,"Positive-tail uncertainty settings changed")
        self.check("calibration and scoring groups resampled separately" in bootstrap["method"] and "thresholds refitted at 97.5%" in bootstrap["method"],"Positive-tail uncertainty method changed")
        result["bootstrap_intervals_independently_rerun"]=False
        return result

    def seed(self,seed,plan,frame,weights,probabilities,expected_splits):
        pair=self.output/f"seed_{seed}";report=read(pair/"report.json")
        self.check(report["seed"]==seed and report["plan_fingerprint"]==plan_fingerprint(plan),"Positive-tail report plan/seed differs")
        training={arm:self.reused_control(pair,expected_splits,plan) if seed==42 and arm=="control" else
            self.training(pair/arm,expected_splits,plan["preregistered_at"],self.output/"policies"/f"{arm}_{seed}.json") for arm in ("control","candidate")}
        initial=read(pair/"matched_initialization.json")
        self.check(training["control"]["initialization"]==training["candidate"]["initialization"]==initial["initialization"],"Positive-tail matched initialization differs")
        self.check(read(training["control"]["run"]/"metadata_schema.json")==read(training["candidate"]["run"]/"metadata_schema.json"),"Positive-tail matched metadata schema differs")
        allowed={"manifest","fold_assignments","output_root","sampling_policy_file","sampling_policy_file_sha256","resume_run_dir"}
        recipes=[{k:v for k,v in training[arm]["config"].items() if k not in allowed} for arm in ("control","candidate")]
        self.check(recipes[0]==recipes[1],"Positive-tail comparison changed an unplanned training factor")
        for arm,tr in training.items():
            self.check(tr["config"]["seed"]==seed,"Positive-tail seed differs")
            self.check(read(self.output/"policies"/f"{arm}_{seed}.json")["metadata_age_median"]==read(tr["run"]/"metadata_schema.json")["age_median"],"Positive-tail preprocessing metadata differs")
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

    def software_evidence(self):
        super().software_evidence()
        path=self.output/"software_verification.json"
        if path.exists():
            software=read(path)
            self.check(all(row.get("log") in software["logs_sha256"] for row in software["checks"]),"Software check lacks a bound log")
            for name,sha in software.get("reporting_source_sha256",{}).items():
                self.binding(ROOT/name,sha,f"Checked budget reporting source changed: {name}")
            for name,sha in software.get("attempt_records_sha256",{}).items():
                attempt=(self.output/name).resolve()
                if self.check(attempt.is_relative_to(self.output),"Software attempt path escapes study"):
                    self.binding(attempt,sha,"Software attempt record changed")
        for name in ("verify_controlled_error_study.py","verify_source_allocation_study.py",
                "verify_positive_tail_study.py","test_verify_positive_tail_study.py",
                "write_source_allocation_report.py","write_positive_tail_report.py","test_write_positive_tail_report.py"):
            self.digest(ROOT/name)

    def preflight(self):
        path=self.output/"preflight_reference.json";record=read(path);self.digest(path)
        origin=local(record["origin_path"])
        self.check(origin==(ROOT/"artifacts/source_allocation_20261106/preflight_verification.json").resolve(),"Unplanned historical preflight reference")
        self.binding(origin,record["origin_sha256"],"Historical preflight changed")
        old=read(origin)
        self.check(record["kind"]=="external_completed_preflight" and record["new_full_verifier_run"] is False and
            record["all_bound_hashes_rechecked"] is True,"Historical preflight reuse was misrepresented")
        self.check(old["status"]=="passed" and old["issues"]==[] and
            record["checked_artifact_count"]==len(old["checked_sha256"]),"Historical preflight incomplete")
        self.binding(ORIGIN/"study_complete.json",old["original_study_complete_sha256"],"Original reference completion changed")
        for name,sha in old["checked_sha256"].items():self.binding(local(name),sha,"Reused preflight artifact changed")

    def run(self):
        if not (self.output/"study_complete.json").exists():raise ValueError("Positive-tail-extension study is not complete.")
        for path in sorted(self.output.rglob("*_complete.json")):self.marker(path)
        plan=self.frozen_plan(self.output,"experiment_plan.json")
        self.digest(self.output/"experiment_plan.json");self.preflight()
        self.check(not any(name in plan for name in ("program_intent","fallback_activation","first_study")),"Positive-tail study misrepresented as an earlier fallback")
        self.check(not (self.output/"fallback_activation.json").exists(),"Unplanned fallback activation in positive-tail study")
        self.check(plan["pilot_seed"]==42 and plan["conditional_repeat_seeds"]==[137,314] and plan["maximum_new_training_runs"]==5,"Positive-tail trial exceeds fixed candidate/seed count")
        self.check(plan["test_inference"] is False and plan["independent_confirmation_eligible"] is False and plan["automatic_promotion"] is False,"Positive-tail study exceeds development-only scope")
        for name,expected in PINS.items():self.binding(self.output/"data"/name,expected,f"Positive-tail pinned partition changed: {name}")
        base=pd.read_csv(self.output/"data/base_training_manifest.csv",low_memory=False)
        fitting=base.loc[base.study_role.eq("fit")].copy();test=base.loc[base.original_fold.eq(0)].copy()
        selection=pd.read_csv(self.output/"data/model_selection_manifest.csv",low_memory=False)
        calibration=pd.read_csv(self.output/"data/calibration_manifest.csv",low_memory=False)
        scored=pd.read_csv(self.output/"data/scored_manifest.csv",low_memory=False)
        audit,frame,weights,probabilities=self.positive_audit(fitting)
        self.compare({"control":weights,"candidate":weights},plan["source_weights"],"Positive-tail source/class probabilities changed")
        self.check(instant(audit["completed_at_utc"])<=instant(plan["preregistered_at"]),"Positive-tail audit followed registration")
        roles=[fitting,selection,calibration,scored,test]
        for i,a in enumerate(roles):
            for b in roles[:i]:
                for key in ("split_group_id","lesion_id","sha256","image_id"):
                    self.check(not set(a[key])&set(b[key]),f"Positive-tail partition overlap: {key}")
                def patients(rows):return {(str(s),str(p).strip()) for s,p in zip(rows.source,rows.patient_id)
                    if not pd.isna(p) and str(p).strip().lower() not in {"","nan","none","null","unknown"}}
                self.check(not patients(a)&patients(b),"Positive-tail known patients cross roles")
        self.check(read(self.output/"baseline/baseline_verification.json")["checkpoint_sha256"]==NATURAL_SHA,"Positive-tail natural reference lineage changed")
        self.digest(self.output/"baseline/baseline_verification.json")
        self.binding(self.output/"baseline/natural_canonical_scores.csv",self.digest(ORIGIN/"baseline/natural_canonical_scores.csv"),"Positive-tail natural cache changed")
        self.binding(ROOT/"artifacts/natural_lesion_20261006/training/run_20261006_174318/best_finetune_model.keras",NATURAL_SHA,"Natural reference checkpoint changed")
        completed=read(self.output/"study_result.json");seeds=[int(x) for x in completed["completed_seeds"]]
        self.check(seeds in ([42],[42,137,314]),"Invalid completed budget seed set")
        results={str(seed):self.seed(seed,plan,frame,weights,probabilities,{"train":fitting,"val":selection,"test":test}) for seed in seeds}
        authorized=results["42"]["pilot_success"]
        self.check(seeds==([42,137,314] if authorized else [42]),"Positive-tail repeat rule violated")
        self.check(completed["unattempted_seeds"]==([] if authorized else [137,314]),"Positive-tail unattempted-seed disclosure differs")
        unscored=[seed for seed in seeds if results[str(seed)]["outer_evaluation_skipped"]]
        self.check(completed["unscored_seeds"]==unscored,"Inner-rejected/unscored seed disclosure differs")
        if not authorized:
            self.check(completed["decision"].get("accepted") is False,"Failed budget pilot accepted")
            self.check(not (self.output/"seed_137").exists() and not (self.output/"seed_314").exists(),"Positive-tail repeats launched after failed pilot")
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
            self.check(completed["decision"]["robust_development_success"]==all(x["passed"] for x in comparisons.values()),"Positive-tail robust decision differs")
        new_runs=list(self.output.glob("seed_*/*/training/run_*"))
        self.check(len(new_runs)==(5 if authorized else 1) and len(new_runs)<=5,"Bounded positive-tail new-run count changed")
        self.check(completed["independent_confirmation"] is False and completed["automatic_promotion"] is False,"Positive-tail study promoted unsupported claims")
        status=read(self.output/"status.json");self.digest(self.output/"status.json")
        self.check(status["status"]=="complete" and status["completed_seeds"]==seeds,"Positive-tail terminal status differs")
        self.software_evidence()
        return {"audit":audit,"completed_seeds":seeds,"unscored_seeds":unscored,"new_training_runs":len(new_runs),
            "seeds":results,"repeats_authorized_by_recomputed_primary_gates":authorized}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args();verifier=PositiveTailVerifier(args.output)
    if not (verifier.output/"study_complete.json").exists():raise SystemExit("Positive-tail study incomplete; no final verification written.")
    result={}
    try:result=verifier.run()
    except Exception as error:verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at":datetime.now(timezone.utc).isoformat(),"status":"passed" if not verifier.issues else "failed",
        "scope":"Independent fitting-only OOF hardness, positive-group probabilities, preserved negatives, budget, eligibility, chronology and point metric verification; no original image reads or model inference.",
        "checks_performed":verifier.checks,"completion_markers_checked":len(verifier.markers),"artifact_hashes_checked":len(verifier.hashes),
        "checked_sha256":{str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):sha for path,sha in sorted(verifier.hashes.items())},"issues":verifier.issues,
        "limitations":["The matched short control is historical, and development cohorts have already been inspected; this is not independent clinical confirmation.",
            "The hypothesis follows earlier development results; reused fitting and selection data are not independent confirmation.",
            "Bootstrap configuration/bindings checked; intervals not independently rerun. Training gradients and decoder outputs not replayed.",
            "Missing patient identities and recorded lesion proxies prevent complete independence claims."]})
    (verifier.output/"final_verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({key:result[key] for key in ("status","checks_performed","completion_markers_checked","artifact_hashes_checked","issues")},indent=2))
    if verifier.issues:raise SystemExit(1)


if __name__=="__main__":main()

