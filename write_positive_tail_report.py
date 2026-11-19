"""Render only independently verified results of the bounded positive-tail study."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from write_source_allocation_report import (ROOT,CONTROL_ORIGIN,NATURAL_SHA,RELEASE_SHA,
    VerifiedRecords,eastern,file_hash,file_link,fingerprint,interval,local_path,metric_row,number,percent,read_json,table)

DEFAULT_STUDY=ROOT/"artifacts/positive_tail_20261106"
DEFAULT_REPORT=ROOT/"POSITIVE_TAIL_STUDY_20261106.md"
LABELS={"control":"Matched control","candidate":"Positive-tail candidate","natural_reference":"Natural reference"}
ARMS=tuple(LABELS)


def validate_pair(seed,pair,plan):
    report,gate=pair["report"],pair["gate"]
    control,candidate=(pair["arms"][arm]["selection"]["selected"] for arm in ("control","candidate"))
    expected=math.isfinite(control["score"]) and math.isfinite(candidate["score"]) and candidate["score"]>control["score"]
    if (gate.get("passed") is not expected or gate.get("control_score")!=control["score"] or
            gate.get("candidate_score")!=candidate["score"] or gate.get("selected_candidate_stage")!=candidate["stage"] or
            gate.get("selected_candidate_epoch")!=candidate["epoch_one_based"] or gate.get("calibration_or_scoring_used") is not False):
        raise ValueError("Inner-selection gate differs from strict specificity improvement.")
    if report.get("seed")!=seed or report.get("plan_fingerprint")!=fingerprint(plan):raise ValueError("Pair plan/seed mismatch.")
    if (report.get("selection_gate")!=gate or report.get("inner_selection_gate_passed") is not expected or
            report.get("outer_evaluation_skipped") is not (not expected)):
        raise ValueError("Pair report misstates inner selection or outer evaluation.")
    if not expected:
        if report.get("pilot_success") is not False or report.get("comparisons")!={}:raise ValueError("Unscored pair claims outer success.")
        if any(k in report for k in ("scoring","calibration","thresholds","bootstrap")) or pair.get("policy") is not None:
            raise ValueError("Unscored pair contains invented outer metrics.")
    else:
        policy=pair.get("policy")
        if not policy or policy.get("target")!=.975 or policy.get("scored_labels_used") is not False or policy.get("thresholds")!=report.get("thresholds"):
            raise ValueError("Scored pair lacks its frozen calibration-only policy.")
        if policy.get("reused_control_scoring_predates_this_policy")!=(seed==42):raise ValueError("Cached control chronology disclosure differs.")
        if set(report.get("scoring",{}))!=set(ARMS):raise ValueError("Missing matched/natural scored reference.")
        bootstrap=report.get("bootstrap",{})
        if bootstrap.get("requested_replicates")!=2000 or bootstrap.get("conditional_on_fitted_models") is not True:
            raise ValueError("Unplanned uncertainty protocol.")


def validate_bundle(bundle):
    result,plan,pairs=bundle["result"],bundle["plan"],bundle["pairs"]
    if bundle["completion"].get("status")!="complete":raise ValueError("Positive-tail study is incomplete.")
    if any(k in plan for k in ("program_intent","fallback_activation","first_study")):raise ValueError("New study is not an earlier fallback.")
    if plan.get("maximum_new_training_runs")!=5 or plan.get("pilot_seed")!=42 or plan.get("conditional_repeat_seeds")!=[137,314]:
        raise ValueError("Unplanned candidate/run/seed bound.")
    if result.get("independent_confirmation") is not False or result.get("automatic_promotion") is not False:
        raise ValueError("Unsupported confirmation or promotion.")
    audit=bundle["audit"]
    if audit.get("training_only") is not True or audit.get("scored_or_calibration_data_used") is not False:
        raise ValueError("Audit is not fitting-only.")
    completed=result.get("completed_seeds")
    if completed not in ([42],[42,137,314]) or set(pairs)!=set(completed):raise ValueError("Unplanned completed seed set.")
    for seed,pair in pairs.items():validate_pair(seed,pair,plan)
    unscored=[seed for seed in completed if not pairs[seed]["gate"]["passed"]]
    if result.get("unscored_seeds")!=unscored:raise ValueError("Unscored seed disclosure differs.")
    passed=pairs[42]["report"]["pilot_success"]
    if completed!=([42,137,314] if passed else [42]) or result.get("unattempted_seeds")!=([] if passed else [137,314]):
        raise ValueError("Conditional repeat rule differs.")
    robust=result["decision"].get("robust_development_success",False)
    if (robust or result["decision"].get("accepted",False)) and (not passed or unscored):
        raise ValueError("Rejected/unscored study claims acceptance.")


def load_evidence(study=DEFAULT_STUDY):
    study=Path(study).resolve();reader=VerifiedRecords(study)
    complete=reader.json(study/"study_complete.json")
    plan,result=(reader.json(study/name) for name in ("experiment_plan.json","study_result.json"))
    reader.json(study/"audit/audit_complete.json")
    audit=reader.json(study/"audit/audit.json")
    group_weights=reader.rows(study/"audit/positive_group_weights.csv")
    baseline=reader.json(study/"baseline/baseline_verification.json")
    if baseline.get("checkpoint_sha256")!=NATURAL_SHA:raise ValueError("Natural reference lineage differs.")
    pairs={}
    for seed in result.get("completed_seeds",[]):
        pair=study/f"seed_{seed}";report=reader.json(pair/"report.json");gate=reader.json(pair/"inner_selection_gate.json")
        policy=reader.json(pair/"frozen_operating_policy.json") if gate.get("passed") else None
        arms={}
        for arm in ("control","candidate"):
            directory=pair/arm;reused=seed==42 and arm=="control";external=None
            if reused:
                external=reader.json(directory/"external_control.json");directory=local_path(external["origin_control_directory"])
                if external.get("reuse_kind")!="external_completed_control" or directory!=CONTROL_ORIGIN.resolve():
                    raise ValueError("Unplanned historical control origin.")
            elif not gate.get("passed") and any((directory/name).exists() for name in
                    ("calibration","scoring","calibration.attempts.json","scoring.attempts.json","scoring_policy_binding.json")):
                raise ValueError("Inner-rejected pair has fresh outer inference evidence.")
            training=reader.json(directory/"training_complete.json");run=local_path(training["run_dir"])
            if run.parent!=(directory/"training").resolve():raise ValueError("Training run escapes arm.")
            selection_path=directory/"selection.json";selection=reader.json(selection_path)
            if gate[arm+"_selection_sha256"]!=reader.used[selection_path.resolve()]:raise ValueError("Selection hash differs from gate.")
            if selection.get("calibration_or_scoring_used") is not False:raise ValueError("Checkpoint selection used outer labels.")
            phases=("training","calibration","scoring") if gate.get("passed") else ("training",)
            arms[arm]={"directory":directory,"run":run,"reused":reused,"external":external,"selection":selection,
                "history":reader.rows(run/"training_history.csv"),"config":reader.json(run/"run_config.json"),
                "attempts":{phase:reader.json(directory/f"{phase}.attempts.json")["attempts"] for phase in phases},
                "budgets":{stage:reader.json(run/f"sampling_budget_{stage}.json") for stage in ("head","finetune")},
                "exposure":reader.json(run/"sampling_exposure_consumed.json")}
        pairs[int(seed)]={"report":report,"gate":gate,"policy":policy,"arms":arms}
    software=None
    if (study/"software_verification.json").exists():
        software=reader.json(study/"software_verification.json")
        if not software.get("checks") or not all(x.get("passed") is True for x in software["checks"]):raise ValueError("Software checks failed.")
        if any(row.get("log") not in software.get("logs_sha256",{}) for row in software["checks"]):raise ValueError("Software check lacks a bound log.")
        for name,sha in software.get("logs_sha256",{}).items():
            path=local_path(name,study);reader.text(path)
            if reader.used[path]!=sha:raise ValueError("Software log hash differs.")
        for name,sha in software.get("attempt_records_sha256",{}).items():
            path=local_path(name,study);reader.json(path)
            if reader.used[path]!=sha:raise ValueError("Software attempt record hash differs.")
    bundle={"study":study,"completion":complete,"plan":plan,"result":result,"audit":audit,"group_weights":group_weights,
        "baseline":baseline,"pairs":pairs,"software":software,"verification":reader.verification,
        "evidence_sha256":{str(path):sha for path,sha in reader.used.items()}}
    validate_bundle(bundle);return bundle


def render(bundle):
    study,plan,result,pairs=(bundle[k] for k in ("study","plan","result","pairs"))
    robust=result["decision"].get("robust_development_success",False)
    outcome=("The positive-tail candidate was rejected at inner model selection; no new outer evaluation was run for the pilot."
        if not pairs[42]["gate"]["passed"] else "The positive-tail candidate met the predefined repeated-seed development criteria."
        if robust else "The positive-tail candidate did not establish a robust development improvement.")
    sections=["# Positive-tail group-emphasis study",outcome,
        "The objective is fewer false positives while preserving at least 95% melanoma sensitivity. The released model is unchanged. "
        "These results are reused development evidence, not independent clinical confirmation.",
        f"Completed {eastern(bundle['completion'].get('completed_at'))} (America/New_York). "+file_link("Frozen plan",study/"experiment_plan.json")+"; "+file_link("Decision",study/"study_result.json")+".",
        "## Fixed hypothesis and controlled change",plan["hypothesis"],
        "This is a new, separately authorized bounded study after the completed November 6 program; it is not an additional fallback "
        "within that earlier program. The hypothesis was informed by prior development outcomes. Exactly one positive-tail rule was fixed before training.",
        "Only original fitting-pool, held-out-group OOF predictions determine weights. Positive binary cross-entropy is computed once "
        "per recorded melanoma lesion ID, then averaged within its patient/recorded-lesion group. Within each source and OOF fold, "
        "the hardest floor(20% of groups) receive weight two; all others receive one. Ties use stable group identity. "
        "Repeated photos do not add votes. Dataset diagnoses were not changed or independently clinically adjudicated.",
        "The original source/class quotas, 25% melanoma mass, exact negative draw identities and positions are preserved. "
        "Only positive positions are resampled using fixed group weights, with uniform lesion and photo conditionals inside a group. "
        "After within-source normalization, expected positive-group probability increases by at most twofold. This is an expected-probability "
        "bound; random realized draw-count ratios are not each guaranteed to stay below two.",
        "Both arms use fresh ImageNet initialization, the unchanged architecture, BCE plus auxiliary diagnosis weight 0.25, preprocessing "
        "and original two head plus four fine epochs. Each epoch consumes 1,000 microbatches of four images with accumulation four: "
        "24,000 image draws and 1,500 nominal optimizer updates per run. Original learning-rate callbacks are unchanged.",
        "Seed 42 reuses the verified November 4 control and its already-known cached predictions; it is not contemporaneously retrained. "
        "Only a passing pilot authorizes two fresh matched pairs (137 and 314), for at most five new training runs. There is no second "
        "weight rule, auxiliary-loss ablation, threshold grid or fallback experiment in this study."]
    summary=bundle["verification"].get("audit",{})
    if summary.get("source_fold_groups"):
        sections += [table(["Source","OOF fold","Positive groups","Weighted groups","Positive IDs"],
            [[x["source"],x["oof_fold"],x["positive_groups"],x["selected_groups"],x["positive_ids"]] for x in summary["source_fold_groups"]])]
    if "selected_positive_ids" in summary:
        sections += [f"The fixed rule selected {summary['weighted_positive_groups']} of {summary['positive_groups']} positive groups, "
            f"containing {summary['selected_positive_ids']} recorded positive IDs and {summary['selected_false_negative_ids']} of "
            f"{summary['false_negative_ids']} descriptive OOF misses. This coverage is a training-only description, not a performance gate or confirmation.",
            f"The maximum expected group probability multiplier is {summary['maximum_expected_image_multiplier']:.4f}; the maximum "
            f"realized draw-count ratio in the fixed seed-42 schedules is {summary['maximum_planned_realized_group_draw_ratio']:.4f}. "
            f"Positive effective patient units change from {summary['positive_effective_patient_units']['control']:.2f} to "
            f"{summary['positive_effective_patient_units']['candidate']:.2f}. Emphasis concentrates existing cases and does not create additional independent patients."]
    sections += ["## Selection and stopping",
        "The selected checkpoint must have strictly higher inner specificity at 95% sensitivity than its matched control before "
        "new calibration or scoring. Either head or fine checkpoints may qualify; there is no late-epoch requirement. A rejected pair "
        "has no newly estimated outer performance. All repeats finish training after pilot authorization; an inner-rejected repeat "
        "receives no outer evaluation and prevents robust acceptance.",
        table(["Seed","Control inner specificity","Candidate inner specificity","Selected stage/epoch","Inner gate","Outer evaluation"],
            [[seed,number(p["gate"]["control_score"]),number(p["gate"]["candidate_score"]),
                f"{p['gate']['selected_candidate_stage']} / {p['gate']['selected_candidate_epoch']}",
                "pass" if p["gate"]["passed"] else "reject","performed" if p["gate"]["passed"] else "omitted"] for seed,p in pairs.items()]),
        "Completed seeds: "+", ".join(map(str,result["completed_seeds"]))+". Unscored seeds: "+(", ".join(map(str,result["unscored_seeds"])) or "none")+
        ". Unattempted conditional seeds: "+(", ".join(map(str,result["unattempted_seeds"])) or "none")+".",
        "Saved decision: "+result["decision"].get("reason","See the recorded repeated-seed gates.")]
    headers=["Arm","Sensitivity","Specificity","Precision","Accuracy","Balanced accuracy","AP","ROC AUC","Confusion matrix"]
    scored=False
    for seed,pair in pairs.items():
        if not pair["gate"]["passed"]:
            sections += [f"### Seed {seed}: outer evaluation omitted",
                "No candidate scoring sensitivity, specificity, precision, accuracy, balanced accuracy, PR-AUC/AP, ROC-AUC, "
                "confusion matrix or uncertainty interval is available for this pair. Inner results are not substituted for those estimates."]
            continue
        scored=True;report=pair["report"]
        sections += [f"## Matched scored results, seed {seed}",
            "Confusion matrices are [[TN, FP], [FN, TP]]. PR-AUC means average precision (AP). Non-melanoma includes other skin cancers.",
            table(headers,[metric_row(LABELS[a],report["scoring"][a]["metrics"]) for a in ARMS]),
            table(["Source"]+headers,[[source]+metric_row(LABELS[a],report["scoring"][a]["by_source"][source])
                for source in sorted(report["scoring"]["control"]["by_source"]) for a in ARMS]),
            "Frozen thresholds: "+"; ".join(f"{LABELS[a]} {report['thresholds'][a]:.9g}" for a in ARMS)+". "
            +"Policy frozen "+eastern(pair["policy"].get("frozen_at"))+" (America/New_York), before fresh scored inference. "
            +("The reused control's scoring predictions predate this policy." if seed==42 else "Both arms use fresh inference.")]
        failures=[];intervals=[]
        for reference,value in report["comparisons"].items():
            reasons=[k.replace("_"," ") for k,v in value["gates"].items() if not v]
            reasons += [s+": "+k.replace("_"," ") for s,details in value["by_source"].items() for k,v in details["checks"].items() if not v]
            failures.append([LABELS[reference],percent(value["false_positive_reduction_fraction"]),"pass" if value["passed"] else "fail","; ".join(reasons) or "none"])
        for reference,value in report["bootstrap"]["comparisons"].items():
            intervals.append([LABELS[reference],*[interval(value[k]) for k in ("sensitivity_change","specificity_change","accuracy_change","balanced_accuracy_change")],
                interval(value["false_positive_reduction_fraction"],"% relative FP reduction"),value["specificity_change"]["valid_replicates"]])
        sections += [table(["Comparator","FP reduction","Joint gate","Failed checks"],failures),
            table(["Comparator","Sensitivity change 95% CI","Specificity change 95% CI","Accuracy change 95% CI","Balanced accuracy change 95% CI","FP reduction 95% CI","Replicates"],intervals)]
    sections += ["## Unchanged evaluation criteria",
        "Original fit, selection, calibration and scoring groups remain fixed. Thresholds are fitted at 97.5% empirical calibration "
        "sensitivity and frozen before fresh scored inference. Scored labels never select thresholds or checkpoints. Acceptance requires "
        "at least 95% scored melanoma sensitivity, at least 20% fewer false positives versus both matched control and natural reference, "
        "no extra total melanoma misses, and higher accuracy and balanced accuracy. Each source may lose at most three percentage points "
        "of sensitivity and at most one detection, with at most a three-point specificity loss.",
        "For repeated-seed acceptance, every seed must preserve the sensitivity, source, no-extra-miss and accuracy guards; mean FP reduction "
        "must reach 20% versus each reference; every paired specificity-change bootstrap lower bound must be positive. Rules are not relaxed after failure."]
    if scored:
        sections += ["Reported 2,000-replicate paired group bootstrap intervals separately resample calibration and scoring groups and refit "
            "thresholds. They condition on fitted models and omit training variability and adaptive development selection. Their configuration "
            "and artifact bindings were independently checked; the independent verifier and renderer did not rerun the bootstrap."]
    else:sections += ["No outer bootstrap was run. No uncertainty interval is invented for the unscored candidate."]
    if len(pairs)==3 and not result["unscored_seeds"]:
        sections += [table(["Comparator","Mean FP reduction","Repeated gate","Failed checks"],
            [[LABELS[r],percent(v["mean_paired_false_positive_reduction"]),"pass" if v["passed"] else "fail",
                "; ".join(k.replace("_"," ") for k,x in v["checks"].items() if not x) or "none"] for r,v in result["decision"]["comparisons"].items()])]
    stages=[];epochs=[];budgets=[];runtimes=[];exposures=[];links=[];new_runs=0;seconds=0.
    for seed,pair in pairs.items():
        for arm,record in pair["arms"].items():
            label=LABELS[arm]+(" (cached Nov 4)" if record["reused"] else "");selected=record["selection"]["selected"]
            new_runs+=int(not record["reused"])
            for candidate in record["selection"]["candidates"]:
                stages.append([seed,label,candidate["stage"],candidate["epoch_one_based"],number(candidate["score"]),
                    "selected" if candidate["sha256"]==selected["sha256"] else "not selected",candidate["sha256"]])
            for row in record["history"]:epochs.append([seed,label,row["stage"],int(row["epoch"])+1,number(float(row["val_operating_score"])),
                number(float(row["val_lesion_pr_auc"])),number(float(row["val_lesion_roc_auc"])),f"{float(row['learning_rate']):.8g}"])
            for stage,value in record["budgets"].items():budgets.append([seed,label,stage,value["epochs"],value["microbatches"],
                value["optimizer_updates"],value["optimizer_update_shortfall"],value["image_draws"]])
            for phase,attempts in record["attempts"].items():
                for i,attempt in enumerate(attempts,1):
                    elapsed=attempt.get("elapsed_seconds")
                    if not record["reused"] and elapsed is not None:seconds+=elapsed
                    runtimes.append([seed,label,phase,i,eastern(attempt.get("started_at")),eastern(attempt.get("finished_at")),
                        "not recorded" if elapsed is None else f"{elapsed/60:.2f}",attempt.get("status","unknown")])
            exposures.extend([seed,label,x["source"],x["target"],x["draws"]] for x in record["exposure"]["class_source"])
            targets=[file_link("Selection",record["directory"]/"selection.json"),file_link("Selected checkpoint",local_path(selected["checkpoint"])),
                file_link("Resumable run",record["run"]),file_link("Configuration",record["run"]/"run_config.json"),
                file_link("Consumed exposure",record["run"]/"sampling_exposure_consumed.json")]
            if pair["gate"]["passed"]:targets += [file_link("Calibration predictions",record["directory"]/"calibration/predictions.csv"),
                file_link("Scored predictions",record["directory"]/"scoring/predictions.csv")]
            links.append(f"Seed {seed}, {label}: "+"; ".join(targets)+".")
    sections += ["## All attempted checkpoints and epochs",table(["Seed","Arm","Stage","Best epoch","Inner specificity@95%","Selection","SHA256"],stages),
        table(["Seed","Arm","Stage","Epoch","Inner specificity@95%","Inner AP","Inner ROC AUC","Learning rate"],epochs),
        "## Actual budget, runtime and exposure",table(["Seed","Arm","Stage","Epochs","Microbatches","Applied updates","Skipped updates","Image draws"],budgets),
        table(["Seed","Arm","Phase","Attempt","Started Eastern","Finished Eastern","Recorded minutes","Status"],runtimes),
        f"The study executed {new_runs} new training runs. Recorded new-phase time totals {seconds/60:.2f} minutes, excluding historical control "
        "time, orchestration, verification and unrecorded interruption gaps. Timestamp and elapsed fields are retained as recorded.",
        table(["Seed","Arm","Source","Melanoma target","Consumed draws"],exposures),
        "## Limits and remaining uncertainty",
        "Hard-positive weighting can shift scores without improving class separation. Lower loss or higher melanoma scores alone do not "
        "establish fewer calibrated false alarms. A failed result rejects this fixed intervention, not all possible improvements; a passing "
        "result supports only this bounded development comparison. Acquisition differences, label uncertainty and representation limitations "
        "are not causally resolved by this experiment.",
        "Known patient/lesion grouping is retained wherever identifiers permit. Missing patient IDs and DERM image-level lesion proxies "
        "prevent a complete independence claim. Reused development cohorts and repeated seeds are not new independent patients. "
        "No eligible untouched confirmation cohort was established; protected test/HIBA/external images were not evaluated.",
        f"The clean natural reference {NATURAL_SHA} is a development target with different historical sampling, budget and selection. "
        f"It is distinct from the archived v0.1 release {RELEASE_SHA}, whose exposed lineage is not used for initialization. No release is replaced or published."]
    verification=bundle["verification"]
    sections += ["## Verification and artifacts",f"Independent verification passed {verification['checks_performed']} checks over "
        f"{verification['artifact_hashes_checked']} hashed artifacts and {verification['completion_markers_checked']} completion markers. "
        "This renderer rechecks every consumed critical record against those saved hashes. "+file_link("Verification",study/"final_verification.json")+"."]
    if bundle.get("software"):
        sections += [table(["Software check","Tests","Passed","Log"],[[x["name"],x.get("tests","not recorded"),x["passed"],
            file_link("Log",local_path(x["log"],study))] for x in bundle["software"]["checks"]]),
            "Overlapping software suites are not additive unique tests or predictive-performance evidence."]
    sections += [file_link("Fitting-only audit",study/"audit/audit.json")+"; "+file_link("Weights",study/"audit/positive_group_weights.csv")+"; "
        +file_link("Report provenance",study/"report_provenance.json")+".",*links]
    return "\n\n".join(sections)+"\n"


def write_report(study=DEFAULT_STUDY,destination=DEFAULT_REPORT):
    destination=Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination.suffix.lower()!=".md":raise ValueError("Report destination must be Markdown inside archive.")
    bundle=load_evidence(study);encoded=render(bundle).encode("utf-8");sha=hashlib.sha256(encoded).hexdigest()
    if destination.exists() and destination.read_bytes()!=encoded:raise ValueError("Existing differing positive-tail report is preserved.")
    provenance={"report_path":str(destination),"report_sha256":sha,"renderer_sha256":file_hash(Path(__file__)),
        "evidence_sha256":bundle["evidence_sha256"],"independent_verification_passed":True,"publication_or_promotion":False,
        "clinical_confirmation":False,"unscored_seeds":bundle["result"]["unscored_seeds"],"bootstrap_independently_rerun_by_renderer":False}
    path=Path(study)/"report_provenance.json"
    if path.exists() and read_json(path)!=provenance:raise ValueError("Existing differing report provenance is preserved.")
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(encoded)
    path.write_text(json.dumps(provenance,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8");return provenance


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--study",type=Path,default=DEFAULT_STUDY)
    parser.add_argument("--report",type=Path,default=DEFAULT_REPORT);args=parser.parse_args()
    result=write_report(args.study,args.report)
    print(json.dumps({key:result[key] for key in ("report_path","report_sha256","unscored_seeds")},indent=2))
