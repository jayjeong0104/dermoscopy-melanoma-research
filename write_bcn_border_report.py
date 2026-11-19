"""Render independently verified results of the bounded BCN border experiment."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from write_source_allocation_report import (ROOT,CONTROL_ORIGIN,NATURAL_SHA,RELEASE_SHA,
    VerifiedRecords,eastern,file_hash,file_link,fingerprint,interval,local_path,metric_row,number,percent,read_json,table)
from write_positive_tail_report import validate_bundle as original_validate_bundle

DEFAULT_STUDY=ROOT/"artifacts/bcn_border_20261106"
DEFAULT_REPORT=ROOT/"BCN_BORDER_STUDY_20261106.md"
LABELS={"control":"Matched control","candidate":"Conservative border trim","natural_reference":"Natural reference"}
ARMS=tuple(LABELS)

def validate_bundle(bundle):
    original_validate_bundle(bundle)
    for seed,pair in bundle["pairs"].items():
        report=pair["report"]
        if not pair["gate"]["passed"]:
            if report.get("bcn_specificity_strictly_higher_vs_control") is not None:
                raise ValueError("Unscored BCN gate is undefined.")
            continue
        original=all(item["passed"] for item in report["comparisons"].values())
        scoring=report["scoring"]
        bcn=scoring["candidate"]["by_source"]["BCN20000"]["specificity"]>scoring["control"]["by_source"]["BCN20000"]["specificity"]
        if report.get("original_primary_gates_passed")!=original or report.get("bcn_specificity_strictly_higher_vs_control")!=bcn:
            raise ValueError("Original or added BCN acceptance gate differs.")
        if report["pilot_success"]!=(original and bcn):raise ValueError("Joint BCN acceptance differs.")
    review=bundle["visual_review"]
    if review.get("approved_for_bounded_research") is not True or review.get("clinical_context_preservation_proven") is not False:
        raise ValueError("Context review missing or overclaimed.")

def load_evidence(study=DEFAULT_STUDY):
    study=Path(study).resolve();reader=VerifiedRecords(study)
    complete=reader.json(study/"study_complete.json")
    plan,result=(reader.json(study/name) for name in ("experiment_plan.json","study_result.json"))
    reader.json(study/"audit/audit_complete.json")
    audit=reader.json(study/"audit/audit.json")
    group_weights=[]
    reader.rows(study/"audit/feasibility.csv")
    reader.rows(study/"audit/applicability.csv")
    visual_review=reader.json(study/"audit/visual_review.json")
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
        "baseline":baseline,"pairs":pairs,"software":software,"verification":reader.verification,"visual_review":visual_review,
        "evidence_sha256":{str(path):sha for path,sha in reader.used.items()}}
    validate_bundle(bundle);return bundle


def render(bundle):
    study,plan,result,pairs,audit=(bundle[k] for k in ("study","plan","result","pairs","audit"))
    accepted=result["decision"].get("accepted",result["decision"].get("robust_development_success",False))
    outcome=("The bounded border candidate established a repeated-seed development gain." if accepted else
        "The bounded border candidate was rejected under the predefined acceptance rules.")
    sections=["# BCN false-positive audit and controlled border experiment",outcome,
        "The objective is higher specificity while preserving at least 95% melanoma sensitivity. These are reused development results; no independent clinical confirmation or released-model replacement is established.",
        "Completed "+eastern(bundle["completion"].get("completed_at"))+". "+file_link("Frozen plan",study/"experiment_plan.json")+"; "+file_link("Decision",study/"study_result.json")+".",
        "## Training-only cause investigation",
        "Only original fitting images, their held-out-group OOF predictions, and saved geometry descriptors informed this intervention. Black framing is associated with false-positive scores within BCN diagnosis/fold strata and within repeated views of the same recorded lesion. These associations cannot identify a single cause: view, magnification, device and capture conditions remain confounded. Labels were not changed or clinically readjudicated.",
        table(["OOF fold","Diagnosis-standardized FPR change, high minus low border","Supported non-melanoma IDs"],
            [[r["oof_fold"],percent(r["standardized_fpr_change"]),r["supported_negatives"]] for r in audit["associations"]["diagnosis_standardized"]]),
        table(["Target","OOF fold","Same-lesion pairs","Mean logit change","Median logit change","Fraction increasing"],
            [[r["target"],r["oof_fold"],r["paired_lesions"],number(r["mean_logit_change"]),number(r["median_logit_change"]),percent(r["positive_change_fraction"])]
                for r in audit["associations"]["within_same_lesion"]]),
        "The historical association descriptor uses a Pillow RGB thumbnail (long edge 96), dark threshold 20, and the outer 10% band; high border means at least 50% dark border pixels. The intervention and preservation audit instead use original full-resolution TensorFlow-decoded pixels. These are distinct measurements.",
        "The paired comparisons are exploratory and not multiplicity-adjusted; a source association is not causal proof of shortcut learning.",
        "## One fixed preprocessing change",
        "The candidate applies symmetric_dark_trim_v1 to decoded uint8 RGB, independently of source, diagnosis and labels. It finds the bounding support of any channel>20, computes the smallest proportional border margin, leaves a 2% margin, and trims symmetrically by at most 10% per side. All-dark images remain unchanged. The original square resize and later augmentation remain unchanged. The same recipe is bound in training, selection, calibration and scoring.",
        "The image audit verifies zero above-threshold pixels removed. This pixel property is not clinical lesion segmentation: very dark tissue may lie below the threshold, and visual review cannot establish preservation for every clinical case.",
        table(["BCN fitting images","Recorded lesions","Changed images","Changed recorded lesions","Mean removed area","Maximum removed area"],
            [[audit["support"]["images"],audit["support"]["recorded_lesions"],audit["feasibility"]["changed_images"],audit["feasibility"]["changed_lesions"],
                percent(audit["feasibility"]["mean_area_removed"]),percent(audit["feasibility"]["maximum_area_removed"])]]),
        file_link("Feasibility records",study/"audit/feasibility.csv")+"; "+file_link("Other-source applicability",study/"audit/applicability.csv")+"; "+file_link("Visual review",study/"audit/visual_review.json")+".",
        "Both arms preserve the entire original V1 draw schedule, source/class/patient/lesion exposure, architecture, loss, fresh ImageNet initialization, metadata masking, 2 head plus 4 fine-tuning epochs, 1,000 microbatches per epoch, batch 4 and accumulation 4. Only candidate preprocessing changes. Seed 42 reuses the verified historical control; it is not a newly trained contemporary comparison.",
        "## Selection, calibration and stopping",
        "Best inner specificity at 95% sensitivity selects the checkpoint, with earliest stage/epoch ties. Candidate specificity must strictly exceed its matched control before any new outer inference. Thresholds use only separate calibration groups at 97.5% empirical sensitivity and freeze before scoring. The protected test/HIBA/external cohorts remain unused.",
        "Original acceptance requires ≥95% scored melanoma sensitivity, ≥20% fewer false positives versus BOTH matched control and natural reference, no extra total melanoma misses, higher accuracy and balanced accuracy, and every source within 3 percentage points of sensitivity and specificity loss with at most 1 extra source miss. This study additionally requires strictly higher BCN specificity versus its matched control.",
        "Only a fully passing pilot authorizes both matched repeat pairs 137/314. All pairs finish training once authorized; inner-rejected pairs receive no new outer inference. Repeated acceptance requires every seed's original safety/accuracy/source guards and BCN improvement, mean FP reduction≥20% versus both references,and every paired specificity-change 95% interval lower bound>0. No fallback candidate or relaxed rule is used.",
        table(["Seed","Control inner specificity","Candidate inner specificity","Selected stage/epoch","Inner gate","Outer evaluation"],
            [[seed,number(pair["gate"]["control_score"]),number(pair["gate"]["candidate_score"]),
              str(pair["gate"]["selected_candidate_stage"])+"/"+str(pair["gate"]["selected_candidate_epoch"]),
              "pass" if pair["gate"]["passed"] else "fail","performed" if pair["gate"]["passed"] else "skipped"]
                for seed,pair in pairs.items()]),
        "Completed seeds: "+", ".join(map(str,result["completed_seeds"]))+". Unattempted seeds: "+(", ".join(map(str,result["unattempted_seeds"])) or "none")+".",
        "Saved decision: "+str(result["decision"].get("reason",result["decision"].get("robust_development_success")))+"."]

    for seed,pair in pairs.items():
        report=pair["report"]
        if not pair["gate"]["passed"]:
            sections += [f"## Seed {seed}: training-only rejection","No calibration threshold, scored confusion matrix or outer metric was estimated for this candidate."]
            continue
        sections += [f"## Matched scored results, seed {seed}","Confusion matrices are [[TN,FP],[FN,TP]]. PR-AUC means average precision (AP). Non-melanoma includes other skin cancers.",
            table(["Arm","Sensitivity","Specificity","Precision","Accuracy","Balanced accuracy","AP","ROC AUC","Confusion matrix"],
                [[LABELS[arm],*[percent(report["scoring"][arm]["metrics"][key]) for key in ("sensitivity","specificity","precision","accuracy","balanced_accuracy")],
                  number(report["scoring"][arm]["metrics"]["pr_auc"]),number(report["scoring"][arm]["metrics"]["roc_auc"]),
                  report["scoring"][arm]["metrics"]["confusion_matrix"]] for arm in ARMS])]
        rows=[]
        for source in sorted(report["scoring"]["control"]["by_source"]):
            for arm in ARMS:
                m=report["scoring"][arm]["by_source"][source]
                rows.append([source,LABELS[arm],*[percent(m[k]) for k in ("sensitivity","specificity","precision","accuracy","balanced_accuracy")],
                    number(m["pr_auc"]),number(m["roc_auc"]),m["confusion_matrix"]])
        sections += [table(["Source","Arm","Sensitivity","Specificity","Precision","Accuracy","Balanced accuracy","AP","ROC AUC","Confusion matrix"],rows),
            "Added BCN specificity gate: "+("pass" if report["bcn_specificity_strictly_higher_vs_control"] else "fail")+".",
            table(["Comparator","FP reduction","Original gates","Failed checks"],[[LABELS[ref],percent(item["false_positive_reduction_fraction"]),
                "pass" if item["passed"] else "fail","; ".join(k.replace("_"," ") for k,v in item["gates"].items() if not v) or "none"]
                for ref,item in report["comparisons"].items()]),
            table(["Comparator","Sensitivity change 95% CI","Specificity change 95% CI","Accuracy change 95% CI","Balanced accuracy change 95% CI","FP reduction 95% CI"],
                [[LABELS[ref],*[interval(metrics[k]) for k in ("sensitivity_change","specificity_change","accuracy_change","balanced_accuracy_change")],
                  interval(metrics["false_positive_reduction_fraction"],"% relative FP reduction")] for ref,metrics in report["bootstrap"]["comparisons"].items()]),
            "Frozen thresholds: "+"; ".join(LABELS[arm]+" "+str(value) for arm,value in report["thresholds"].items())+". Frozen "+eastern(pair["policy"]["frozen_at"])+". Cached control scoring predates this policy, as explicitly recorded."]
    sections += ["## Uncertainty and remaining bottleneck",
        "The 2,000 paired group bootstrap replicates independently resample calibration and scoring groups and refit thresholds; they condition on fixed fitted models and omit adaptive development selection and training variation. The independent verifier checks bindings/configuration and point metrics, not a second bootstrap run.",
        "A failed result rejects this fixed conservative border candidate. It does not establish that black framing is irrelevant or identify whether morphology, magnification, acquisition, or label uncertainty principally limits BCN discrimination. Remaining source-specific false positives and sensitivity must guide any separately authorized investigation.",
        "Known patient/lesion groups remain separated wherever IDs exist; missing patient IDs and DERM image proxies prevent complete independence claims. Reused development cohorts and repeat seeds are not independent patients. No eligible untouched confirmation cohort was established.",
        "## Attempted checkpoints, budget and runtime"]
    checkpoints=[];epochs=[];budgets=[];attempts=[];links=[];total=0.;runs=0
    for seed,pair in pairs.items():
        for arm,record in pair["arms"].items():
            label=LABELS[arm]+(" (cached Nov 4)" if record["reused"] else "")
            runs+=int(not record["reused"])
            selected=record["selection"]["selected"]
            for choice in record["selection"]["candidates"]:
                checkpoints.append([seed,label,choice["stage"],choice["epoch_one_based"],number(choice["score"]),
                    "selected" if choice["sha256"]==selected["sha256"] else "not selected",choice["sha256"]])
            for row in record["history"]:epochs.append([seed,label,row["stage"],int(row["epoch"])+1,number(float(row["val_operating_score"])),
                number(float(row["val_lesion_pr_auc"])),number(float(row["val_lesion_roc_auc"]))])
            for stage,budget in record["budgets"].items():budgets.append([seed,label,stage,budget["epochs"],budget["microbatches"],budget["optimizer_updates"],budget["optimizer_update_shortfall"],budget["image_draws"]])
            for phase,items in record["attempts"].items():
                for i,attempt in enumerate(items,1):
                    elapsed=attempt.get("elapsed_seconds")
                    if elapsed is not None and not record["reused"]:total+=elapsed
                    attempts.append([seed,label,phase,i,eastern(attempt.get("started_at")),eastern(attempt.get("finished_at")),
                        "not recorded" if elapsed is None else f"{elapsed/60:.2f}",attempt["status"]])
            targets=[file_link("Selection",record["directory"]/"selection.json"),file_link("Checkpoint",local_path(selected["checkpoint"])),
                file_link("Resumable run",record["run"]),file_link("Configuration",record["run"]/"run_config.json"),
                file_link("Consumed exposure",record["run"]/"sampling_exposure_consumed.json")]
            if pair["gate"]["passed"]:targets.extend(file_link(role+" predictions",record["directory"]/role/"predictions.csv") for role in ("calibration","scoring"))
            links.append(f"Seed {seed}, {label}: "+"; ".join(targets)+".")
    sections += [table(["Seed","Arm","Stage","Best epoch","Inner specificity@95%","Selection","SHA256"],checkpoints),
        table(["Seed","Arm","Stage","Epoch","Inner specificity@95%","AP","ROC AUC"],epochs),
        table(["Seed","Arm","Stage","Epochs","Microbatches","Applied updates","Skipped updates","Image draws"],budgets),
        table(["Seed","Arm","Phase","Attempt","Started Eastern","Finished Eastern","Recorded minutes","Status"],attempts),
        f"New training runs: {runs}. Recorded new-phase time: {total/60:.2f} minutes, excluding verification, orchestration and unrecorded interruptions. Attempt rows retain their saved statuses; an interrupted process may have an unfinished historical status.",
        "## Verification and artifacts",
        f"Independent verification passed {bundle['verification']['checks_performed']} checks across {bundle['verification']['artifact_hashes_checked']} hashed artifacts and {bundle['verification']['completion_markers_checked']} completion markers. This renderer rechecks consumed records against saved verification hashes.",
        file_link("Verification",study/"final_verification.json")+"; "+file_link("Fitting-only audit",study/"audit/audit.json")+"; "+file_link("Report provenance",study/"report_provenance.json")+".",
        "The clean natural reference "+NATURAL_SHA+" has a different historical budget/selection and is an absolute development benchmark. The archived v0.1 release "+RELEASE_SHA+" is preserved and never supplies initialization."]
    if bundle["software"]:
        sections += [table(["Software check","Tests","Passed","Log"],[[x["name"],x.get("tests","not recorded"),x["passed"],file_link("Log",local_path(x["log"],study))] for x in bundle["software"]["checks"]])]
    sections+=links
    return "\n\n".join(sections)+"\n"

def write_report(study=DEFAULT_STUDY,destination=DEFAULT_REPORT):
    destination=Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()) or destination.suffix.lower()!=".md":raise ValueError("Report destination must be Markdown inside archive.")
    bundle=load_evidence(study);encoded=render(bundle).encode("utf-8");sha=hashlib.sha256(encoded).hexdigest()
    if destination.exists() and destination.read_bytes()!=encoded:raise ValueError("Existing differing BCN border report is preserved.")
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


