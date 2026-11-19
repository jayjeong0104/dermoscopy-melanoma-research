"""Create a separately reviewed report; never modify frozen study/report bytes."""
from __future__ import annotations
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"artifacts/bcn_border_20261106"
ORIGINAL=ROOT/"BCN_BORDER_STUDY_20261106.md"
REVIEWED=ROOT/"BCN_BORDER_STUDY_20261106_REVIEWED.md"
ORIGINAL_SHA="aa99918a35244556b0cf02e4037ccae19643737ac0d6e7bb3c5f0a2d6cba7210"
ORIGIN=ROOT/"artifacts/training_error_study_20261104/seed_42/control"

def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def rows(path):
    with Path(path).open(newline="",encoding="utf-8") as stream:return list(csv.DictReader(stream))
def local(value):
    text=str(value).replace("\\","/")
    if text.startswith("/mnt/") and len(text)>7:
        if str(ROOT)[1:3]==":\\":text=text[5].upper()+":/"+text[7:]
    if len(text)>2 and text[1:3]==":/" and str(ROOT).startswith("/"):
        text="/mnt/"+text[0].lower()+text[2:]
    path=Path(text);return path if path.is_absolute() else ROOT/path

def selected_inner(directory):
    selection=read(directory/"selection.json")["selected"]
    run=local(read(directory/"training_complete.json")["run_dir"])
    history=rows(run/"training_history.csv")
    chosen=[r for r in history if r["stage"]==selection["stage"] and int(r["epoch"])+1==selection["epoch_one_based"]]
    if len(chosen)!=1:raise ValueError("Selected history row is ambiguous.")
    row=chosen[0];score=float(row["val_operating_score"])
    if score!=selection["score"] or score!=max(float(r["val_operating_score"]) for r in history):
        raise ValueError("Selected checkpoint does not maximize frozen inner objective.")
    identities={(r["source"],r["lesion_id"],r["split_group_id"],int(r["target"])) for r in rows(run/"val_split.csv")}
    positive=sum(r[3] for r in identities);negative=len(identities)-positive
    tp=round(float(row["val_lesion_recall"])*positive);tn=round(float(row["val_lesion_specificity"])*negative)
    fp=negative-tn;fn=positive-tp
    metrics={"support":len(identities),"positive_support":positive,"negative_support":negative,
        "true_positives":tp,"false_negatives":fn,"false_positives":fp,"true_negatives":tn,
        "sensitivity":tp/positive,"specificity":tn/negative,"precision":tp/(tp+fp),
        "accuracy":(tp+tn)/len(identities),"balanced_accuracy":.5*(tp/positive+tn/negative),
        "pr_auc":float(row["val_lesion_pr_auc"]),"roc_auc":float(row["val_lesion_roc_auc"]),
        "confusion_matrix":[[tn,fp],[fn,tp]]}
    for key,logged in (("sensitivity","val_lesion_recall"),("specificity","val_lesion_specificity"),("precision","val_lesion_precision")):
        if not math.isclose(metrics[key],float(row[logged]),abs_tol=1e-12,rel_tol=0):raise ValueError("Integer confusion reconstruction disagrees with logged "+key)
    paths=[directory/"selection.json",directory/"training_complete.json",run/"training_history.csv",run/"val_split.csv"]
    return metrics,identities,paths

def replace_once(text,before,after):
    if text.count(before)!=1:raise ValueError("Expected report correction anchor is missing or ambiguous.")
    return text.replace(before,after,1)

def metric_table(values):
    labels={"control":"Matched control","candidate":"Conservative border trim"}
    lines=["| Inner-selection metric | Matched control | Border candidate |","| --- | ---: | ---: |"]
    for key,label in (("sensitivity","Melanoma sensitivity"),("specificity","Specificity"),("precision","Precision"),
                      ("accuracy","Overall accuracy"),("balanced_accuracy","Balanced accuracy")):
        lines.append("| "+label+" | "+" | ".join(f"{100*values[a][key]:.2f}%" for a in labels)+" |")
    for key,label in (("pr_auc","PR-AUC (AP)"),("roc_auc","ROC-AUC")):
        lines.append("| "+label+" | "+" | ".join(f"{values[a][key]:.4f}" for a in labels)+" |")
    for key,label in (("false_positives","False positives"),("false_negatives","Missed melanomas")):
        lines.append("| "+label+" | "+" | ".join(str(values[a][key]) for a in labels)+" |")
    lines.append("| Confusion matrix [[TN, FP], [FN, TP]] | "+" | ".join(str(values[a]["confusion_matrix"]) for a in labels)+" |")
    return "\n".join(lines)

def main():
    if sha(ORIGINAL)!=ORIGINAL_SHA:raise ValueError("Frozen report hash changed.")
    plan=read(STUDY/"experiment_plan.json");verification=read(STUDY/"final_verification.json")
    if verification["status"]!="passed" or verification["issues"]:raise ValueError("Final verification did not pass.")
    for name,expected in plan["code_sha256"].items():
        if sha(ROOT/name)!=expected:raise ValueError("Frozen source changed: "+name)
    result=read(STUDY/"study_result.json")
    if result["completed_seeds"]!=[42] or result["unscored_seeds"]!=[42] or result["decision"]["accepted"] is not False:
        raise ValueError("Reviewed correction is limited to the completed inner-rejected pilot.")
    report=read(STUDY/"seed_42/report.json")
    if not report["outer_evaluation_skipped"] or any(k in report for k in ("scoring","calibration","bootstrap","thresholds")):
        raise ValueError("Unexpected outer metrics.")
    values={};identities={};inputs=[ORIGINAL,STUDY/"experiment_plan.json",STUDY/"final_verification.json",
        STUDY/"study_result.json",STUDY/"seed_42/report.json",STUDY/"audit/audit.json",STUDY/"inner_selection_comparison.json"]
    for arm,directory in (("control",ORIGIN),("candidate",STUDY/"seed_42/candidate")):
        values[arm],identities[arm],used=selected_inner(directory);inputs+=used
    expected={(r["source"],r["lesion_id"],r["split_group_id"],int(r["target"])) for r in rows(STUDY/"data/model_selection_manifest.csv")}
    if identities["control"]!=identities["candidate"] or identities["candidate"]!=expected:
        raise ValueError("Inner-selection cohort identities differ.")
    inputs.append(STUDY/"data/model_selection_manifest.csv")
    comparison=read(STUDY/"inner_selection_comparison.json")
    compare_saved_summary(comparison,values)
    inputs+=[ROOT/"derive_bcn_inner_selection_result.py",ROOT/"artifacts/training_error_study_20261104/audit/audited_lesions.csv"]
    inputs += [local(name) for name in comparison["input_sha256"]]
    text=ORIGINAL.read_text(encoding="utf-8")
    audit=read(STUDY/"audit/audit.json")
    old_table=["| OOF fold | Diagnosis-standardized FPR change, high minus low border | Supported non-melanoma IDs |","| --- | --- | --- |"]
    new_table=["| OOF fold | Diagnosis-standardized FPR change, high minus low border (percentage points) | Supported non-melanoma IDs |","| --- | --- | --- |"]
    for row in audit["associations"]["diagnosis_standardized"]:
        old_table.append(f"| {row['oof_fold']} | {100*row['standardized_fpr_change']:.2f}% | {row['supported_negatives']} |")
        new_table.append(f"| {row['oof_fold']} | {100*row['standardized_fpr_change']:+.2f} pp | {row['supported_negatives']} |")
    text=replace_once(text,"\n".join(old_table),"\n".join(new_table))
    text=replace_once(text,"The paired comparisons are exploratory and not multiplicity-adjusted; a source association is not causal proof of shortcut learning.",
        "The paired comparisons are exploratory and not multiplicity-adjusted; a source association is not causal proof of shortcut learning. In the original fitting-only OOF audit, the high-border group had246 false positives among270 non-melanoma recorded lesions; the other group had840 among1,192. Thus77.35% of those false positives occurred outside the high-border category. Framing does not account for the full error pattern, and this category is distinct from the new trimming rule.")
    old_uncertainty="The 2,000 paired group bootstrap replicates independently resample calibration and scoring groups and refit thresholds; they condition on fixed fitted models and omit adaptive development selection and training variation. The independent verifier checks bindings/configuration and point metrics, not a second bootstrap run."
    new_uncertainty="The 2,000-replicate calibration/scoring bootstrap was planned only for candidates passing inner selection. It was not run for this rejected candidate. No outer comparison, calibrated operating threshold, repeated-seed comparison, or confidence interval was produced. The single-seed inner results below are descriptive and selection-biased, because the same inner cohort selected the checkpoint. They are not fresh confirmation."
    text=replace_once(text,old_uncertainty,new_uncertainty)
    text=replace_once(text,"The same recipe is bound in training, selection, calibration and scoring.",
        "The same recipe was planned for training, selection, calibration and scoring; only training and inner selection ran for this rejected candidate.")
    anchor="No calibration threshold, scored confusion matrix or outer metric was estimated for this candidate."
    supplement=anchor+"\n\n### Descriptive aggregate inner-selection results\n\nThese results use the same 2,469 recorded lesion IDs (173 melanoma, 2,296 non-melanoma) that selected the checkpoints. Both the checkpoint and the descriptive operating threshold were chosen using these inner labels; the95.38% sensitivity is not the result of a separately calibrated operating policy. They aggregate all sources and are not BCN-specific performance estimates.\n\n"+metric_table(values)+"\n\nBoth selected checkpoints detected165 of173 melanomas. The candidate produced21 additional inner false positives (804 to825), with specificity lower by0.91 percentage points. No source-specific candidate operating results were estimated, because the predefined inner gate prevented outer evaluation. The candidate remains rejected."
    text=replace_once(text,anchor,supplement)
    text=replace_once(text,"# BCN false-positive audit and controlled border experiment",
        "# BCN false-positive audit and controlled border experiment\n\nReviewed report: reporting-only corrections clarify units and unexecuted evaluation, and add independently reconstructed descriptive inner metrics. The frozen source report and all study rules, artifacts and decisions remain unchanged.")
    for before,after in (("had246","had 246"),("among270","among 270"),("had840","had 840"),("among1,192","among 1,192"),("Thus77.35%","Thus 77.35%"),("the95.38%","the 95.38%"),("detected165 of173","detected 165 of 173"),("produced21","produced 21"),("to825","to 825"),("by0.91","by 0.91")):
        text=text.replace(before,after)
    encoded=text.encode("utf-8")
    if REVIEWED.exists() and REVIEWED.read_bytes()!=encoded:raise ValueError("Existing differing reviewed report preserved.")
    REVIEWED.write_bytes(encoded)
    provenance={"created_at":datetime.now(timezone.utc).isoformat(),"scope":"Post-run reporting-only corrections; no model, threshold, data, frozen source or decision changes.",
        "original_report_path":str(ORIGINAL),"original_report_sha256":ORIGINAL_SHA,"reviewed_report_path":str(REVIEWED),"reviewed_report_sha256":sha(REVIEWED),
        "corrections":["Relabel FPR differences as percentage points.","Clarify planned bootstrap was not executed; no outer inference or repeat seeds ran.",
            "Add aggregate selection-biased inner metrics reconstructed from selected histories and identical cohort support; candidate source metrics remain unavailable."],
        "utility_sha256":sha(Path(__file__)),"evidence_sha256":{str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in inputs},
        "frozen_code_hashes_rechecked":len(plan["code_sha256"]),"inner_metrics":values,"outcome_changed":False}
    destination=STUDY/"reviewed_report_provenance.json"
    if destination.exists():raise ValueError("Existing reviewed provenance preserved.")
    destination.write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"reviewed_report":str(REVIEWED),"sha256":provenance["reviewed_report_sha256"],"inner_metrics":values},indent=2))

def compare_saved_summary(comparison,values):
    for field in ("new_inference","threshold_calibration_performed","bootstrap_performed","replicate_training_performed","source_specific_candidate_metrics_available"):
        if comparison[field] is not False:raise ValueError("Descriptive summary exceeds inner-only scope.")
    for name,expected in comparison["input_sha256"].items():
        if sha(local(name))!=expected:raise ValueError("Summary input changed: "+name)
    if comparison["code_sha256"]!=sha(ROOT/"derive_bcn_inner_selection_result.py"):
        raise ValueError("Summary derivation source changed.")
    for arm,metrics in values.items():
        saved=comparison["arms"][arm]
        for key in ("sensitivity","specificity","precision","accuracy","balanced_accuracy","roc_auc"):
            if not math.isclose(metrics[key],saved[key],abs_tol=1e-12,rel_tol=0):raise ValueError("Independent inner metric differs: "+arm+" "+key)
        if not math.isclose(metrics["pr_auc"],saved["pr_auc_average_precision"],abs_tol=1e-12,rel_tol=0):raise ValueError("Independent AP differs.")
        for key,short in (("true_negatives","TN"),("false_positives","FP"),("false_negatives","FN"),("true_positives","TP")):
            if metrics[key]!=saved[short]:raise ValueError("Independent confusion count differs.")
        if metrics["confusion_matrix"]!=saved["confusion_matrix"]:raise ValueError("Confusion matrix differs.")
    data=rows(ROOT/"artifacts/training_error_study_20261104/audit/audited_lesions.csv")
    negatives=[r for r in data if r["source"]=="BCN20000" and int(r["target"])==0]
    counts={}
    for flag,name in (("true","high_border"),("false","other_border")):
        selected=[r for r in negatives if r["high_border_dark"].lower()==flag]
        counts[name]={"false_positives":sum(r["false_positive"].lower()=="true" for r in selected),"negative_recorded_lesions":len(selected)}
    if counts!=comparison["fitting_only_bcn_border_counts"]:raise ValueError("Fitting BCN counts differ.")
    fraction=counts["other_border"]["false_positives"]/sum(row["false_positives"] for row in counts.values())
    if not math.isclose(fraction,comparison["fitting_only_bcn_fp_outside_high_border_fraction"],abs_tol=1e-12,rel_tol=0):raise ValueError("BCN outside-border fraction differs.")

if __name__=="__main__":main()

