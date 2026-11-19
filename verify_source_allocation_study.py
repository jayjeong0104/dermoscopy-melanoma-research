"""Independently verify the bounded source-allocation study from saved artifacts.

No original image access, GPU inference, threshold search or bootstrap rerun.
Shared helpers are from the standalone verifier, not the production experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from verify_controlled_error_study import (ROOT, KEYS, IDENTITY, ARMS, PINS, NATURAL_SHA,
    Verifier, read, local, instant, ordered, threshold_for, point_metrics, operating_gates,
    freeze_chronology)

DEFAULT = ROOT / "artifacts/source_allocation_20261106"
ORIGIN = ROOT / "artifacts/training_error_study_20261104"
CONTROL_SHA = "4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f"
META = ("source", "image_id", "sha256", "image_path", "lesion_id", "split_group_id",
        "patient_id", "target", "diagnosis", "diagnosis_label_available", "width", "height")


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def fit_metadata(frame):
    required = list(META) + ["study_role", "original_fold"]
    if frame.empty or not set(required) <= set(frame):
        raise ValueError("Missing fitting metadata.")
    if not frame.study_role.eq("fit").all() or not frame.original_fold.isin([2,3,4]).all():
        raise ValueError("Source masses must use fitting-only rows.")
    if frame.duplicated(["source","image_id"]).any() or frame.sha256.duplicated().any():
        raise ValueError("Duplicate fitting identities.")
    if not frame.target.isin([0,1]).all() or not frame.target.eq(frame.diagnosis.eq("MEL").astype(int)).all():
        raise ValueError("Invalid fitting labels.")
    result=frame.sort_values(["source","image_id"]).reset_index(drop=True).copy()
    for column in META:
        if column=="patient_id":
            result[column]=result[column].map(lambda p: None if pd.isna(p) or str(p).strip().lower()
                in {"","none","nan","null","unknown"} else str(p).strip())
            result[column]=result[column].astype(object).where(result[column].notna(),None)
        elif column in {"target","diagnosis_label_available","width","height"}:
            numbers=pd.to_numeric(result[column],errors="raise")
            if not np.isfinite(numbers).all() or not numbers.eq(numbers.astype(int)).all():
                raise ValueError("Noninteger fitting metadata.")
            result[column]=numbers.astype(int)
        else:
            if result[column].isna().any() or result[column].astype(str).str.strip().eq("").any():
                raise ValueError("Missing fitting identity.")
            result[column]=result[column].astype(str)
    known=result.diagnosis_label_available.eq(1)
    if (not result.diagnosis_label_available.isin([0,1]).all() or
            not result.loc[known,"diagnosis"].isin({"AK","BCC","BKL","DF","MEL","NV","SCC","VASC"}).all() or
            not result.loc[~known,"diagnosis"].eq("UNKNOWN").all()):
        raise ValueError("Invalid auxiliary diagnosis mask.")
    if result[["width","height"]].le(0).any().any():
        raise ValueError("Nonpositive fitting resolution.")
    def patient(row):
        p=row.patient_id
        missing=pd.isna(p) or str(p).strip().lower() in {"","none","nan","null","unknown"}
        return (str(row.source),"lesion",str(row.lesion_id)) if missing else (str(row.source),"patient",str(p).strip())
    result["patient_unit"]=[patient(row) for row in result.itertuples()]
    if result.groupby(["source","lesion_id"])[["split_group_id","target","diagnosis","diagnosis_label_available","patient_unit"]].nunique().ne(1).any().any():
        raise ValueError("A recorded lesion crosses fitting labels or groups.")
    if result.groupby("patient_unit").split_group_id.nunique().ne(1).any():
        raise ValueError("A known patient crosses groups.")
    if result.groupby("split_group_id").original_fold.nunique().ne(1).any():
        raise ValueError("A fitting group crosses original folds.")
    return result


def recompute_allocation(frame):
    """Derive both source allocations and their unchanged conditional sampling."""
    frame=fit_metadata(frame)
    counts, weights, probabilities=[],{},{}
    for arm,unit in (("control","patient_unit"),("candidate","lesion_id")):
        masses={}
        probability=np.zeros(len(frame),dtype=float)
        for target,class_mass in ((0,.75),(1,.25)):
            selected=frame.loc[frame.target.eq(target)]
            mass_count=selected.groupby("source")[unit].nunique()
            if mass_count.empty:
                raise ValueError("Both fitting classes are required.")
            masses[str(target)]={str(source):float(count/mass_count.sum()) for source,count in mass_count.items()}
            for source,rows in selected.groupby("source"):
                patients=rows.patient_unit.nunique()
                lesions=rows.groupby("patient_unit").lesion_id.transform("nunique").to_numpy()
                photos=rows.groupby(["patient_unit","lesion_id"]).image_id.transform("size").to_numpy()
                probability[rows.index]=class_mass*masses[str(target)][source]/patients/lesions/photos
                if arm=="control":
                    counts.append({"source":str(source),"target":target,"images":len(rows),
                        "recorded_lesion_ids":int(rows.lesion_id.nunique()),"patient_units":int(patients)})
        weights[arm],probabilities[arm]=masses,probability
    return frame,counts,weights,probabilities


def quota(weights,total):
    if total<0 or total!=int(total) or not len(weights) or not np.isfinite(weights).all() or min(weights)<0 or not math.isclose(sum(weights),1.,abs_tol=1e-12):
        raise ValueError("Invalid source quota input.")
    real=np.asarray(weights,dtype=float)*total
    counts=np.floor(real).astype(int)
    order=np.argsort(-(real-counts),kind="stable")
    counts[order[:total-int(counts.sum())]]+=1
    return counts


def scheduled_indices(frame,probabilities,weights,seed,total):
    """Recreate the frozen schedule from its published sampling specification."""
    rng=np.random.default_rng(seed)
    samples=[]
    for target,mass in ((0,3*total//4),(1,total//4)):
        sources=sorted(weights[str(target)])
        for source,count in zip(sources,quota([weights[str(target)][s] for s in sources],mass)):
            indices=np.flatnonzero(frame.source.eq(source)&frame.target.eq(target))
            conditional=probabilities[indices]/probabilities[indices].sum()
            samples.extend(rng.choice(indices,size=int(count),replace=True,p=conditional))
    samples=np.asarray(samples,dtype=int)
    rng.shuffle(samples)
    return samples


def expected_mass_summary(frame,probabilities):
    table=frame.copy()
    for arm in ("control","candidate"): table[arm]=probabilities[arm]
    def summarize(rows):
        result={}
        for name,columns in (("images",["source","image_id"]),("recorded_lesions",["source","lesion_id"]),("patient_units",["patient_unit"])):
            masses=rows.groupby(columns)[["control","candidate"]].sum()
            value={"units":len(masses)}
            for arm in ("control","candidate"):
                p=masses[arm].to_numpy();conditional=p/p.sum()
                value[arm]={"total_probability":float(p.sum()),"effective_units_conditional":float(1/np.square(conditional).sum()),
                    "maximum_unit_probability":float(p.max()),"minimum_unit_probability":float(p.min()),
                    "maximum_unit_conditional_probability":float(conditional.max())}
            ratio=masses.candidate/masses.control
            value["candidate_to_control_ratio"]={"minimum":float(ratio.min()),"median":float(ratio.median()),"maximum":float(ratio.max())}
            result[name]=value
        return result
    return {"all_classes":summarize(table),"by_class":{str(target):summarize(rows) for target,rows in table.groupby("target")}}


def reused_control_chronology(original_policy, original_completion, new_policy, registered_at):
    """Preexisting control scoring is disclosed, never portrayed as newly blinded."""
    return (new_policy.get("reused_control_scoring_predates_this_policy") is True and
        original_policy.get("scored_labels_used") is False and new_policy.get("scored_labels_used") is False and
        original_policy.get("target")==new_policy.get("target")==.975 and
        original_policy["thresholds"]["control"]==new_policy["thresholds"]["control"] and
        instant(original_policy["frozen_at"])<=instant(original_completion["completed_at"])<instant(registered_at)<=instant(new_policy["frozen_at"]))


class SourceVerifier(Verifier):
    def __init__(self,output=DEFAULT):
        super().__init__(output)

    def marker(self,path,stack=None):
        self.digest(path)
        return super().marker(path,stack)

    def attempts(self,path):
        self.digest(path)
        return super().attempts(path)

    def software_evidence(self):
        path=self.output/"software_verification.json"
        if not path.exists(): return
        record=read(path);self.digest(path)
        self.check(bool(record["checks"]) and all(x["passed"] is True for x in record["checks"]),"Software verification contains a failed check")
        for name,expected in record["logs_sha256"].items():
            log=(self.output/name).resolve()
            if self.check(log.is_relative_to(self.output),"Software evidence log escapes study directory"):
                self.binding(log,expected,f"Software evidence log changed: {name}")
        for name,expected in record.get("pretraining_source_sha256",{}).items():
            self.binding(ROOT/name,expected,f"Pretraining checked source changed: {name}")

    def training(self,directory,expected,plan_at,policy_path):
        result=super().training(directory,expected,plan_at,policy_path)
        for name in ("training_complete.json","training.attempts.json","selection.json"):
            self.digest(directory/name)
        for name in ("run_config.json","training_history.csv","model_initialization.json","metadata_schema.json",
                "sampling_budget_head.json","sampling_budget_finetune.json","sampling_exposure_consumed.json",
                "train_split.csv","val_split.csv","test_split.csv"):
            self.digest(result["run"]/name)
        return result

    def source_audit(self,fitting):
        directory=self.output/"audit"
        self.marker(directory/"audit_complete.json")
        marker=read(directory/"audit_complete.json")
        report=read(directory/"source_allocation_audit.json")
        self.check(marker["input_sha256"]==report["input"]["sha256"]==PINS["base_training_manifest.csv"],"Source audit uses an unpinned input")
        self.binding(local(report["input"]["path"]),marker["input_sha256"],"Source audit input changed")
        self.check(report["training_only"] is True and report["scored_or_calibration_data_used"] is False and
            report["input"]["non_fitting_rows_used_for_statistics"] is False and
            marker["training_launched"] is False and marker["model_outputs_read"] is False and marker["input_images_read"] is False,
            "Source audit inspected nonfitting information")
        self.check(len(report["guards"])==8 and all(v is True for v in report["guards"].values()),"Source audit guard failed")
        for name,sha in report["code"].items(): self.binding(ROOT/name,sha,f"Source audit code changed: {name}")
        frame,counts,weights,probabilities=recompute_allocation(fitting)
        metadata_sha=object_sha(frame[list(META)].to_dict("records"))
        self.check(metadata_sha==marker["fitting_metadata_sha256"]==report["fitting_metadata_sha256"],"Audit fitting metadata digest differs")
        self.check(object_sha(frame[["source","image_id","original_fold","study_role"]].to_dict("records"))==report["fitting_role_identity_sha256"],"Audit fitting role digest differs")
        self.check(len(report["source_class_counts"])==len(counts),"Source/class count coverage differs")
        for actual,saved in zip(counts,report["source_class_counts"]): self.compare(actual,saved,"Independent fitting source/class counts")
        exposure=pd.read_csv(directory/"fit_expected_exposure.csv")
        self.same_rows(exposure,frame,["source","image_id","lesion_id","target"],"Audit exposure image coverage")
        self.check([tuple(json.loads(p)) for p in exposure.patient_unit]==list(frame.patient_unit),"Audit patient-unit identities differ")
        for arm in ("control","candidate"):
            saved=read(directory/f"{arm}_source_weights.json")
            self.compare(weights[arm],saved,f"Independent {arm} source mass")
            self.compare(weights[arm],report[f"{arm}_source_weights"],f"Audit reported {arm} source mass")
            self.check(np.allclose(exposure[f"{arm}_probability"],probabilities[arm],rtol=0,atol=1e-15),f"Audit {arm} image probability differs")
            for stage,total in (("head",8000),("finetune",16000)):
                expected=[]
                for target,mass in ((0,3*total//4),(1,total//4)):
                    sources=sorted(weights[arm][str(target)])
                    expected += [{"source":s,"target":target,"draws":int(n)} for s,n in
                        zip(sources,quota([weights[arm][str(target)][s] for s in sources],mass))]
                self.compare(expected,report["planned_stage_quotas"][arm][stage],f"{arm}/{stage}: audit quotas differ")
        self.check(np.allclose(exposure.candidate_to_control_ratio,probabilities["candidate"]/probabilities["control"],rtol=0,atol=1e-12),"Audit exposure ratio differs")
        concentration=expected_mass_summary(frame,probabilities)
        self.compare(concentration,report["expected_mass_summaries"],"Independent expected exposure concentration")
        return {"source_class_counts":counts,"source_weights":weights,
            "conditionals":"Uniform patient, then recorded lesion, then photo within each source/class.",
            "expected_mass_summaries":concentration,"clinical_independence_claim":False},frame,weights,probabilities,report

    def reused_control(self,pair,expected_splits,plan):
        path=pair/"control/external_control.json"
        record=read(path)
        self.binding(path,plan["control_reuse"]["reference_sha256"],"External control record changed")
        self.check(record["reuse_kind"]=="external_completed_control" and record["seed"]==42,"Unexpected control reuse kind")
        self.check(record["new_training"] is False and record["new_inference"] is False and
            record["scored_cache_predates_current_threshold_freeze"] is True,"Historical control reuse is not disclosed")
        origin=local(record["origin_control_directory"])
        self.check(origin==(ORIGIN/"seed_42/control").resolve(),"Unexpected historical control directory")
        for name,sha in record["files_sha256"].items():
            self.binding(local(name),sha,f"Reused control artifact changed: {name}")
        markers=[]
        for name in ("training_complete.json","calibration/inference_complete.json","scoring/inference_complete.json"):
            self.marker(origin/name)
            markers.append((origin/name).resolve())
        self.check(set(map(local,record["completion_markers"]))==set(markers),"External completion marker coverage changed")
        for marker in markers:
            def check_leaves(path):
                self.check(record["files_sha256"].get(str(path.relative_to(ROOT)).replace("\\","/"))==self.digest(path),f"External record omits completion binding: {path}")
                for name,sha in read(path)["outputs_sha256"].items():
                    leaf=(path.parent/name).resolve()
                    self.check(record["files_sha256"].get(str(leaf.relative_to(ROOT)).replace("\\","/"))==sha,f"External record omits completed artifact: {leaf}")
                    if leaf.name.endswith("_complete.json"): check_leaves(leaf)
            check_leaves(marker)
        original_plan=read(ORIGIN/"experiment_plan.json")
        self.check(record["runtime"]==plan["runtime"]==original_plan["runtime"],"Reused runtime differs from fresh candidate")
        for name,expected in PINS.items():
            self.check(record["matched_inputs"][name]==expected,f"Reused data partition differs: {name}")
        trained=self.training(origin,expected_splits,original_plan["preregistered_at"],self.output/"policies/control_42.json")
        self.check(trained["selected"]["sha256"]==record["selected"]["sha256"]==CONTROL_SHA,"Reused selected checkpoint differs")
        self.check(local(record["run_dir"])==trained["run"] and local(record["selected"]["checkpoint"])==local(trained["selected"]["checkpoint"]),"Reuse run/checkpoint path mismatch")
        for role in ("calibration","scoring"):
            value=record["predictions"][role]
            self.check(local(value["path"])==(origin/role/"predictions.csv").resolve(),f"Unexpected reused {role} predictions")
            self.binding(local(value["path"]),value["sha256"],f"Reused {role} prediction content changed")
        historical=record["historical_frozen_policy"]
        historical_path=local(historical["path"])
        self.check(historical_path==(ORIGIN/"seed_42/frozen_operating_policy.json").resolve(),"Historical control policy path changed")
        self.binding(historical_path,historical["sha256"],"Historical frozen policy changed")
        self.check(historical["control_threshold"]==read(historical_path)["thresholds"]["control"],"Historical control threshold differs")
        binding=read(origin/"scoring_policy_binding.json")
        self.binding(historical_path,binding["policy_sha256"],"Historical control inference policy changed")
        old_cal=self.attempts(origin/"calibration.attempts.json");old_score=self.attempts(origin/"scoring.attempts.json")
        self.check(freeze_chronology(read(historical_path),binding,
            max(x["finished_at"] for x in old_cal if x.get("status")=="complete"),min(x["started_at"] for x in old_score)),"Historical control threshold chronology invalid")
        self.digest(origin/"scoring_policy_binding.json")
        self.check(not (pair/"control/training").exists() and not (pair/"control/scoring").exists(),"Reused control presented as a new training/inference run")
        trained["origin"],trained["reuse_record"]=origin,record
        return trained

    def sampling(self,seed,frame,weights,probabilities,training):
        result={}
        counts_by_arm={}
        for arm in ("control","candidate"):
            policy=read(self.output/"policies"/f"{arm}_{seed}.json")
            self.check(policy["version"]==1 and policy["kind"]=="source_class_patient_lesion_photo" and
                policy["positive_fraction"]==.25 and "negative_weights" not in policy,f"{arm}: intervention exceeded source masses")
            self.check(policy["content_sha256"]==object_sha({k:v for k,v in policy.items() if k!="content_sha256"}),f"{arm}: policy content digest differs")
            self.check(policy["metadata_sha256"]==object_sha(frame[list(META)].to_dict("records")),f"{arm}: policy fitting metadata differs")
            self.check(set(policy["stages"])=={"head","finetune"},f"{arm}: training stages changed")
            self.compare(weights[arm],policy["source_probabilities_given_class"],f"{arm}: policy source weights")
            saved_probability=np.asarray([x["expected_probability"] for x in policy["images"]])
            self.check(np.allclose(probabilities[arm],saved_probability,rtol=0,atol=1e-15),f"{arm}: expected image probabilities differ")
            self.check([(x["source"],x["image_id"]) for x in policy["images"]]==list(zip(frame.source,frame.image_id)),f"{arm}: policy image identities differ")
            scheduled=Counter(); stage_counts={}
            for stage,spec in policy["stages"].items():
                draws=np.asarray(spec["draw_indices"],dtype=int)
                expected=spec["epochs"]*spec["steps_per_epoch"]*spec["batch_size"]
                epochs,stage_seed=(2,seed) if stage=="head" else (4,seed+1000003)
                self.check(spec["epochs"]==epochs and spec["steps_per_epoch"]==1000 and spec["batch_size"]==4 and spec["seed"]==stage_seed,f"{arm}/{stage}: schedule budget/seed changed")
                self.check(len(draws)==expected and ((draws>=0)&(draws<len(frame))).all(),f"{arm}/{stage}: invalid draw schedule")
                self.check(np.array_equal(draws,scheduled_indices(frame,probabilities[arm],weights[arm],stage_seed,expected)),f"{arm}/{stage}: sampled image sequence differs")
                rows=frame.iloc[draws]
                count=Counter(zip(rows.source,rows.target)); stage_counts[stage]=count; scheduled.update(count)
                self.check(int(rows.target.sum())==expected//4,f"{arm}/{stage}: total melanoma exposure changed")
                for target,mass in ((0,3*expected//4),(1,expected//4)):
                    sources=sorted(weights[arm][str(target)])
                    desired=quota([weights[arm][str(target)][s] for s in sources],mass)
                    for source,value in zip(sources,desired):
                        self.check(count[(source,target)]==int(value),f"{arm}/{stage}/{source}/{target}: source quota changed")
            exposure=read(training[arm]["run"]/"sampling_exposure_consumed.json")
            self.check(dict(scheduled)=={(x["source"],x["target"]):x["draws"] for x in exposure["class_source"]},f"{arm}: consumed exposure differs from schedule")
            self.check(exposure["draws"]==24000==sum(scheduled.values()),f"{arm}: draw budget changed")
            for _,rows in frame.groupby(["source","target"]):
                p=saved_probability[rows.index]; p=p/p.sum()
                patient=pd.DataFrame({"unit":rows.patient_unit.to_numpy(),"probability":p}).groupby("unit").probability.sum()
                self.check(np.allclose(patient,1/len(patient),rtol=0,atol=1e-12),f"{arm}: conditional patient exposure is not uniform")
            counts_by_arm[arm]=stage_counts
            result[arm]={"class_source":exposure["class_source"],"patient_units":exposure["patient_units"],
                "lesion_units":exposure["lesion_units"],"draws":exposure["draws"]}
        for _,rows in frame.groupby(["source","target"]):
            a=probabilities["control"][rows.index];b=probabilities["candidate"][rows.index]
            self.check(np.allclose(a/a.sum(),b/b.sum(),rtol=0,atol=1e-12),"Within-source/class patient/lesion/photo allocation changed")
        self.check(not all(counts_by_arm["control"][s]==counts_by_arm["candidate"][s] for s in counts_by_arm["control"]),"Source intervention changed no realized source quotas")
        return result

    def seed(self,seed,plan,frame,weights,probabilities,expected_splits):
        pair=self.output/f"seed_{seed}"
        report=read(pair/"report.json");policy=read(pair/"frozen_operating_policy.json")
        self.check(policy["target"]==.975 and policy["scored_labels_used"] is False,"Calibration policy changed")
        self.binding(self.output/"data/calibration_manifest.csv",policy["calibration_manifest_sha256"],"Frozen calibration partition changed")
        self.check(policy["reused_control_scoring_predates_this_policy"]==(seed==42) and
            report["control_reuse"]["external"]==(seed==42),"Pair reuse provenance differs")
        training={}
        for arm in ("control","candidate"):
            training[arm]=self.reused_control(pair,expected_splits,plan) if seed==42 and arm=="control" else self.training(
                pair/arm,expected_splits,plan["preregistered_at"],self.output/"policies"/f"{arm}_{seed}.json")
        self.check(training["control"]["initialization"]==training["candidate"]["initialization"]==read(pair/"matched_initialization.json")["initialization"],"Matched initialization differs")
        self.check(read(training["control"]["run"]/"metadata_schema.json")==read(training["candidate"]["run"]/"metadata_schema.json"),"Matched metadata schema differs")
        allowed={"manifest","fold_assignments","output_root","sampling_policy_file","sampling_policy_file_sha256","resume_run_dir"}
        a,b=[{k:v for k,v in training[arm]["config"].items() if k not in allowed} for arm in ("control","candidate")]
        self.check(a==b,"Matched recipe/runtime differs beyond bound artifact paths")
        for arm,tr in training.items():
            self.check(tr["config"]["seed"]==seed,f"{arm}: initialization seed differs")
            self.check(read(self.output/"policies"/f"{arm}_{seed}.json")["metadata_age_median"]==
                read(tr["run"]/"metadata_schema.json")["age_median"],f"{arm}: unknown metadata preprocessing changed")
        result={"training":{},"sampling":self.sampling(seed,frame,weights,probabilities,training),"thresholds":{},"calibration":{},"scoring":{}}
        for arm,tr in training.items():
            result["training"][arm]={"selected":tr["selected"],"budgets":tr["budgets"],"initialization_sha256":tr["initialization"]["sha256"],
                "reused":seed==42 and arm=="control"}
            if seed==42 and arm=="control":
                old_policy=read(local(tr["reuse_record"]["historical_frozen_policy"]["path"]))
                old_complete=read(tr["origin"]/"scoring/inference_complete.json")
                self.check(reused_control_chronology(old_policy,old_complete,policy,plan["preregistered_at"]),"Reused control chronology/threshold was misrepresented")
                continue
            binding=read(pair/arm/"scoring_policy_binding.json")
            self.binding(pair/"frozen_operating_policy.json",binding["policy_sha256"],f"{arm}: scored policy hash changed")
            cal=self.attempts(pair/arm/"calibration.attempts.json");score=self.attempts(pair/arm/"scoring.attempts.json")
            cal_end=max(x["finished_at"] for x in cal if x.get("status")=="complete")
            score_start=min(x["started_at"] for x in score)
            self.check(freeze_chronology(policy,binding,cal_end,score_start),f"{arm}: calibration/freeze/scoring chronology invalid")
        calibration=pd.read_csv(pair/"calibration_scores.csv");scoring=pd.read_csv(pair/"scoring_scores.csv")
        self.check(not set(calibration.split_group_id)&set(scoring.split_group_id),"Calibration/scoring group overlap")
        for role,values in (("calibration",calibration),("scoring",scoring)):
            manifest=pd.read_csv(self.output/"data"/f"{'scored' if role=='scoring' else role}_manifest.csv",low_memory=False)
            self.same_rows(values,manifest[KEYS].drop_duplicates(),KEYS,f"{role}: exact pinned lesion coverage")
            for arm in ARMS:
                threshold=threshold_for(calibration.target,calibration[arm],.975)
                self.check(threshold==policy["thresholds"][arm]==report["thresholds"][arm],f"{arm}: threshold differs from calibration only")
                result["thresholds"][arm]=threshold
                point={"metrics":point_metrics(values.target,values[arm],threshold),"by_source":{str(s):point_metrics(g.target,g[arm],threshold) for s,g in values.groupby("source")}}
                self.compare(point,report[role][arm],f"{role}/{arm}: independent metrics")
                result[role][arm]=point
                if arm=="natural_reference":
                    raw=pd.read_csv(self.output/"baseline/natural_canonical_scores.csv")
                else:
                    directory=training[arm]["origin"] if seed==42 and arm=="control" else pair/arm
                    raw,_=self.image_aggregation(directory/role,manifest,training[arm]["selected"]["sha256"],"scored" if role=="scoring" else role)
                merged=values.merge(raw[KEYS+["direct_probability"]],on=KEYS,validate="one_to_one")
                self.check(len(merged)==len(values) and np.array_equal(merged[arm],merged.direct_probability),f"{role}/{arm}: scores differ from bound cache")
        decisions=pd.read_csv(pair/"scored_decisions.csv")
        for arm in ARMS:
            actual=ordered(decisions.loc[decisions.arm.eq(arm)]);expected=ordered(scoring)
            self.same_rows(actual,expected,KEYS,f"{arm}: decision identity")
            self.check(np.array_equal(actual.prediction,(expected[arm]>=result["thresholds"][arm]).astype(int)),f"{arm}: decision mismatch")
        compared={ref:operating_gates(result["scoring"]["candidate"],result["scoring"][ref]) for ref in ("control","natural_reference")}
        self.compare(compared,report["comparisons"],"Independent acceptance gates")
        result["comparisons"]=compared;result["pilot_success"]=all(x["passed"] for x in compared.values())
        self.check(result["pilot_success"]==report["pilot_success"],"Saved primary decision differs")
        bootstrap=report["bootstrap"]
        self.check(bootstrap["seed"]==20261104 and bootstrap["requested_replicates"]==2000 and bootstrap["conditional_on_fitted_models"] is True,"Bootstrap configuration changed")
        self.check("calibration and scoring groups resampled separately" in bootstrap["method"] and "thresholds refitted at 97.5%" in bootstrap["method"],"Bootstrap method changed")
        result["bootstrap_intervals_independently_rerun"]=False
        return result

    def run(self):
        if not (self.output/"study_complete.json").exists():
            raise ValueError("Source-allocation study is not complete.")
        for path in sorted(self.output.rglob("*_complete.json")): self.marker(path)
        plan=self.frozen_plan(self.output,"experiment_plan.json")
        self.check(plan["pilot_seed"]==42 and plan["conditional_repeat_seeds"]==[137,314] and
            plan["maximum_new_training_runs"]==5,"Bounded study candidate/seed scope changed")
        self.check(plan["test_inference"] is False and plan["independent_confirmation_eligible"] is False and
            plan["automatic_promotion"] is False,"Study scope exceeds reused development evaluation")
        for name,expected in PINS.items(): self.binding(self.output/"data"/name,expected,f"Pinned partition changed: {name}")
        base=pd.read_csv(self.output/"data/base_training_manifest.csv",low_memory=False)
        fit=base.loc[base.study_role.eq("fit")].copy()
        selection=pd.read_csv(self.output/"data/model_selection_manifest.csv",low_memory=False)
        test=base.loc[base.original_fold.eq(0)].copy()
        audit,frame,weights,probabilities,audit_report=self.source_audit(fit)
        self.check(instant(audit_report["completed_at_utc"])<=instant(plan["preregistered_at"]),"Training metadata audit followed registration")
        self.compare(weights,plan["source_weights"],"Frozen source allocations differ from independent audit")
        calibration=pd.read_csv(self.output/"data/calibration_manifest.csv",low_memory=False)
        scored=pd.read_csv(self.output/"data/scored_manifest.csv",low_memory=False)
        roles=[fit,selection,calibration,scored,test]
        for i,a in enumerate(roles):
            for b in roles[:i]:
                for key in ("split_group_id","lesion_id","sha256","image_id"):
                    self.check(not set(a[key])&set(b[key]),f"Main partition {key} overlap")
                def known_patients(rows):
                    return {(str(s),str(p).strip()) for s,p in zip(rows.source,rows.patient_id)
                        if not pd.isna(p) and str(p).strip().lower() not in {"","none","nan","null","unknown"}}
                self.check(not known_patients(a)&known_patients(b),"Main partition known-patient overlap")
        self.check(read(self.output/"baseline/baseline_verification.json")["checkpoint_sha256"]==NATURAL_SHA,"Natural checkpoint lineage changed")
        self.binding(self.output/"baseline/natural_canonical_scores.csv",self.digest(ORIGIN/"baseline/natural_canonical_scores.csv"),"Natural cache differs from original verified canonical scores")
        self.binding(ROOT/"artifacts/natural_lesion_20261006/training/run_20261006_174318/best_finetune_model.keras",NATURAL_SHA,"Natural checkpoint bytes changed")
        completed=read(self.output/"study_result.json")
        seeds=[int(x) for x in completed["completed_seeds"]]
        results={str(seed):self.seed(seed,plan,frame,weights,probabilities,{"train":fit,"val":selection,"test":test}) for seed in seeds}
        authorized=results["42"]["pilot_success"]
        self.check(seeds==([42,137,314] if authorized else [42]),"Conditional seed rule changed")
        self.check(completed["unattempted_seeds"]==([] if authorized else [137,314]),"Unattempted seeds differ")
        if not authorized:
            self.check(completed["decision"].get("accepted") is False,"Failed pilot accepted")
            self.check(not (self.output/"seed_137").exists() and not (self.output/"seed_314").exists(),"Unauthorized repeated training")
        else:
            comparisons={}
            for reference in ("control","natural_reference"):
                values=[results[str(s)]["comparisons"][reference] for s in seeds]
                reduction=float(np.mean([x["false_positive_reduction_fraction"] for x in values]))
                checks={"every_seed_sensitivity_and_source_limits":all(x["gates"]["scoring_sensitivity_at_least_95_percent"] and x["gates"]["all_source_regression_limits_pass"] for x in values),
                    "every_seed_no_extra_misses_and_higher_accuracies":all(x["gates"]["no_additional_total_false_negatives"] and x["gates"]["overall_accuracy_strictly_higher"] and x["gates"]["balanced_accuracy_strictly_higher"] for x in values),
                    "mean_paired_false_positive_reduction_at_least_20_percent":reduction>=.20-1e-12,
                    "every_seed_bootstrap_specificity_lower_bound_positive":all(read(self.output/f"seed_{s}"/"report.json")["bootstrap"]["comparisons"][reference]["specificity_change"]["lower_95"]>0 for s in seeds)}
                comparisons[reference]={"checks":checks,"passed":all(checks.values()),"mean_paired_false_positive_reduction":reduction}
            self.compare(comparisons,completed["decision"]["comparisons"],"Independent repeated-seed decision")
            self.check(completed["decision"]["robust_development_success"]==all(x["passed"] for x in comparisons.values()),"Repeated-seed acceptance differs")
        self.check(completed["independent_confirmation"] is False and completed["automatic_promotion"] is False,"Unsupported confirmation/promotion")
        self.software_evidence()
        return {"source_audit":audit,"completed_seeds":seeds,"seeds":results,"repeats_authorized_by_recomputed_primary_gates":authorized}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    args=parser.parse_args();verifier=SourceVerifier(args.output)
    if not (verifier.output/"study_complete.json").exists(): raise SystemExit("Study incomplete; no final verification written.")
    result={}
    try: result=verifier.run()
    except Exception as error: verifier.issues.append(f"Verification stopped: {type(error).__name__}: {error}")
    verifier.digest(Path(__file__))
    result.update({"verified_at":datetime.now(timezone.utc).isoformat(),"status":"passed" if not verifier.issues else "failed",
        "scope":"Independent saved-artifact checks and point metric recomputation; no original image reads, model inference, or threshold tuning.",
        "checks_performed":verifier.checks,"completion_markers_checked":len(verifier.markers),"artifact_hashes_checked":len(verifier.hashes),
        "checked_sha256":{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha for p,sha in sorted(verifier.hashes.items())},"issues":verifier.issues,
        "limitations":["Control seed42 predictions existed before this study; content and policy equivalence are checked, not prospective blinding.",
            "Bootstrap settings checked; intervals not independently rerun. Saved gradients and decoder outputs not replayed.",
            "Recorded lesion IDs include DERM image proxies; missing patient identifiers prevent complete independence claims.",
            "Repeatedly inspected development cohorts cannot establish independent clinical performance."]})
    (verifier.output/"final_verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","checks_performed","completion_markers_checked","artifact_hashes_checked","issues")},indent=2))
    if verifier.issues: raise SystemExit(1)


if __name__=="__main__": main()
