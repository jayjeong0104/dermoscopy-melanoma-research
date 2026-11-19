"""Honest scored/unscored reports and verified immutable evidence bindings."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import write_positive_tail_report as writer


def metric(fp):
    return {"sensitivity":1.,"specificity":(100-fp)/100,"precision":10/(10+fp),"accuracy":(110-fp)/110,
        "balanced_accuracy":(1+(100-fp)/100)/2,"pr_auc":.6,"roc_auc":.9,"confusion_matrix":[[100-fp,fp],[0,10]]}


def example(study,scored=False):
    plan={"hypothesis":"Capped positive-group emphasis may improve specificity at high sensitivity.",
        "pilot_seed":42,"conditional_repeat_seeds":[137,314],"maximum_new_training_runs":5}
    arms={}
    for arm in ("control","candidate"):
        directory=study/("historical_control" if arm=="control" else "seed_42/candidate");run=directory/"training/run_example"
        selected={"stage":"head" if arm=="candidate" and scored else "finetune","epoch_one_based":2 if arm=="candidate" and scored else 3,
            "score":.7 if arm=="candidate" and scored else .65,"sha256":("a" if arm=="control" else "b")*64,
            "checkpoint":str(run/"best_model.keras")}
        arms[arm]={"directory":directory,"run":run,"reused":arm=="control","external":None,
            "selection":{"selected":selected,"candidates":[selected],"calibration_or_scoring_used":False},
            "history":[{"stage":stage,"epoch":epoch,"val_operating_score":.6+epoch*.01,"val_lesion_pr_auc":.4,
                "val_lesion_roc_auc":.8,"learning_rate":1e-5} for stage,n in (("head",2),("finetune",4)) for epoch in range(n)],
            "config":{},"budgets":{stage:{"epochs":n,"microbatches":n*1000,"optimizer_updates":n*250,
                "optimizer_update_shortfall":0,"image_draws":n*4000} for stage,n in (("head",2),("finetune",4))},
            "exposure":{"class_source":[{"source":"DERM12345","target":1,"draws":362}]},
            "attempts":{phase:[{"started_at":"2026-11-06T20:00:00+00:00","finished_at":"2026-11-06T20:30:00+00:00",
                "elapsed_seconds":1800.,"status":"complete"}] for phase in (("training","calibration","scoring") if scored else ("training",))}}
    selected=arms["candidate"]["selection"]["selected"]
    gate={"evaluated_at":"2026-11-06T20:40:00+00:00","passed":scored,"control_score":.65,
        "candidate_score":selected["score"],"selected_candidate_stage":selected["stage"],"selected_candidate_epoch":selected["epoch_one_based"],
        "control_selection_sha256":"pending","candidate_selection_sha256":"pending","calibration_or_scoring_used":False}
    report={"seed":42,"plan_fingerprint":writer.fingerprint(plan),"pilot_success":False,"selection_gate":gate,
        "inner_selection_gate_passed":scored,"outer_evaluation_skipped":not scored,"comparisons":{}}
    policy=None
    if scored:
        thresholds={"control":.1,"candidate":.2,"natural_reference":.03}
        policy={"target":.975,"scored_labels_used":False,"thresholds":thresholds,
            "reused_control_scoring_predates_this_policy":True,"frozen_at":"2026-11-06T20:50:00+00:00"}
        comparison={"passed":False,"gates":{"false_positives_reduced_at_least_20_percent":False},
            "false_positive_reduction_fraction":-.5,"by_source":{"DERM12345":{"checks":{"specificity_loss_at_most_3pp":False}}}}
        ci={"lower_95":-.2,"upper_95":.01,"valid_replicates":2000}
        report.update(thresholds=thresholds,scoring={a:{"metrics":metric(fp),"by_source":{"DERM12345":metric(fp),"HAM10000":metric(fp)}}
            for a,fp in (("control",20),("candidate",30),("natural_reference",15))},
            comparisons={r:deepcopy(comparison) for r in ("control","natural_reference")},
            bootstrap={"requested_replicates":2000,"conditional_on_fitted_models":True,"comparisons":{r:{k:deepcopy(ci) for k in
                ("sensitivity_change","specificity_change","accuracy_change","balanced_accuracy_change","false_positive_reduction_fraction")}
                for r in ("control","natural_reference")}})
    return {"study":study,"plan":plan,"completion":{"status":"complete","completed_at":"2026-11-06T21:00:00+00:00"},
        "result":{"decision":{"accepted":False,"reason":"Fixed candidate rejected."},"completed_seeds":[42],"unattempted_seeds":[137,314],
            "unscored_seeds":[] if scored else [42],"independent_confirmation":False,"automatic_promotion":False},
        "audit":{"training_only":True,"scored_or_calibration_data_used":False},
        "group_weights":[{"source":"A","split_group_id":"G","group_weight":2}],"baseline":{"checkpoint_sha256":writer.NATURAL_SHA},
        "pairs":{42:{"report":report,"gate":gate,"policy":policy,"arms":arms}},"software":None,"evidence_sha256":{},
        "verification":{"checks_performed":12,"artifact_hashes_checked":10,"completion_markers_checked":4,
            "audit":{"source_fold_groups":[{"source":"A","oof_fold":0,"positive_groups":10,"selected_groups":2,"positive_ids":15}]}}}


def persist(bundle):
    study=bundle["study"];paths=[]
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
        paths.append(path);return writer.file_hash(path)
    def save_csv(path,rows):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",newline="",encoding="utf-8") as stream:
            output=csv.DictWriter(stream,fieldnames=list(rows[0]));output.writeheader();output.writerows(rows)
        paths.append(path)
    pair=bundle["pairs"][42]
    for arm,record in pair["arms"].items():
        directory,run=record["directory"],record["run"]
        pair["gate"][arm+"_selection_sha256"]=save(directory/"selection.json",record["selection"])
        save(directory/"training_complete.json",{"run_dir":str(run)})
        for phase,attempts in record["attempts"].items():save(directory/f"{phase}.attempts.json",{"attempts":attempts})
        save(run/"run_config.json",record["config"]);save(run/"sampling_exposure_consumed.json",record["exposure"])
        for stage,budget in record["budgets"].items():save(run/f"sampling_budget_{stage}.json",budget)
        save_csv(run/"training_history.csv",record["history"])
    save(study/"seed_42/control/external_control.json",{"reuse_kind":"external_completed_control",
        "origin_control_directory":str(pair["arms"]["control"]["directory"])})
    for name,key in (("study_complete.json","completion"),("experiment_plan.json","plan"),("study_result.json","result"),
            ("audit/audit.json","audit"),("baseline/baseline_verification.json","baseline")):
        save(study/name,bundle[key])
    save(study/"audit/audit_complete.json",{"status":"complete"})
    save_csv(study/"audit/positive_group_weights.csv",bundle["group_weights"])
    save(study/"seed_42/report.json",pair["report"]);save(study/"seed_42/inner_selection_gate.json",pair["gate"])
    if pair["policy"]:save(study/"seed_42/frozen_operating_policy.json",pair["policy"])
    verification={**bundle["verification"],"status":"passed","issues":[],
        "checked_sha256":{str(path.relative_to(writer.ROOT)):writer.file_hash(path) for path in paths}}
    (study/"final_verification.json").write_text(json.dumps(verification),encoding="utf-8")


class PositiveTailReportTests(unittest.TestCase):
    def setUp(self):
        scratch=writer.ROOT/"artifacts/test_scratch";scratch.mkdir(exist_ok=True)
        self.temp=TemporaryDirectory(dir=scratch);self.directory=Path(self.temp.name)

    def tearDown(self):self.temp.cleanup()

    def test_inner_reject_has_no_invented_outer_numbers_or_old_fallback_claim(self):
        bundle=example(self.directory);writer.validate_bundle(bundle);text=writer.render(bundle)
        self.assertIn("rejected at inner model selection",text);self.assertIn("No candidate scoring sensitivity",text)
        self.assertIn("No outer bootstrap was run",text);self.assertIn("Unscored seeds: 42",text)
        self.assertNotIn("| Arm | Sensitivity |",text);self.assertNotIn("Frozen thresholds:",text)
        self.assertNotIn("Calibration predictions",text);self.assertNotIn("Fallback activation",text)
        self.assertIn("random realized draw-count ratios",text);self.assertIn("at most five new training runs",text)

    def test_scored_result_includes_all_metrics_sources_intervals_and_chronology(self):
        bundle=example(self.directory,True);writer.validate_bundle(bundle);text=writer.render(bundle)
        for value in ("| DERM12345 | Positive-tail candidate |","| HAM10000 | Positive-tail candidate |",
                "[[70, 30], [0, 10]]","-20.00 to +1.00 pp","specificity loss at most 3pp",
                "Policy frozen 2026-11-06T15:50:00-05:00","scoring predictions predate this policy"):
            self.assertIn(value,text)

    def test_improved_head_epoch_is_eligible_and_tie_is_not(self):
        bundle=example(self.directory,True);writer.validate_bundle(bundle)
        for score in (.65,.64,float("nan")):
            broken=deepcopy(bundle);pair=broken["pairs"][42]
            pair["arms"]["candidate"]["selection"]["selected"]["score"]=score;pair["gate"]["candidate_score"]=score
            with self.subTest(score=score),self.assertRaisesRegex(ValueError,"Inner-selection gate"):writer.validate_bundle(broken)

    def test_unscored_pair_cannot_claim_metrics_or_acceptance(self):
        for field,value in (("scoring",{}),("bootstrap",{}),("thresholds",{}),("pilot_success",True)):
            bundle=example(self.directory);bundle["pairs"][42]["report"][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):writer.validate_bundle(bundle)
        bundle=example(self.directory);bundle["result"]["decision"]["accepted"]=True
        with self.assertRaises(ValueError):writer.validate_bundle(bundle)

    def test_repeats_only_after_pilot_and_unscored_repeat_cannot_be_accepted(self):
        bundle=example(self.directory,True);bundle["pairs"][42]["report"]["pilot_success"]=True
        with self.assertRaisesRegex(ValueError,"Conditional repeat"):writer.validate_bundle(bundle)
        bundle["result"].update(completed_seeds=[42,137,314],unattempted_seeds=[],unscored_seeds=[137])
        for seed,scored in ((137,False),(314,True)):
            pair=deepcopy(example(self.directory,scored)["pairs"][42]);pair["report"]["seed"]=seed
            if pair["policy"]:pair["policy"]["reused_control_scoring_predates_this_policy"]=False
            bundle["pairs"][seed]=pair
        writer.validate_bundle(bundle)
        bundle["result"]["decision"]["robust_development_success"]=True
        with self.assertRaises(ValueError):writer.validate_bundle(bundle)

    def test_new_study_rejects_fallback_fields_wrong_scope_or_changed_plan(self):
        for field in ("fallback","protected","changed","incomplete"):
            bundle=example(self.directory)
            if field=="fallback":bundle["plan"]["program_intent"]={}
            elif field=="protected":bundle["audit"]["scored_or_calibration_data_used"]=True
            elif field=="changed":bundle["plan"]["hypothesis"]="Retuned."
            else:bundle["completion"]["status"]="running"
            with self.subTest(field=field),self.assertRaises(ValueError):writer.validate_bundle(bundle)

    def test_verified_metadata_tree_loads_and_mutation_is_detected(self):
        bundle=example(self.directory);persist(bundle)
        with patch.object(writer,"CONTROL_ORIGIN",bundle["pairs"][42]["arms"]["control"]["directory"]):
            loaded=writer.load_evidence(self.directory)
            self.assertEqual(loaded["result"]["unscored_seeds"],[42])
            path=self.directory/"audit/positive_group_weights.csv";path.write_text(path.read_text()+"\n",encoding="utf-8")
            with self.assertRaises(ValueError):writer.load_evidence(self.directory)

    def test_inner_rejected_run_rejects_outer_artifacts_even_if_unreferenced(self):
        bundle=example(self.directory);persist(bundle)
        (bundle["pairs"][42]["arms"]["candidate"]["directory"]/"scoring").mkdir()
        with patch.object(writer,"CONTROL_ORIGIN",bundle["pairs"][42]["arms"]["control"]["directory"]),self.assertRaisesRegex(ValueError,"fresh outer"):
            writer.load_evidence(self.directory)

    def test_failed_or_missing_final_verification_is_not_reportable(self):
        bundle=example(self.directory);persist(bundle);path=self.directory/"final_verification.json"
        value=json.loads(path.read_text());value["status"]="failed";path.write_text(json.dumps(value),encoding="utf-8")
        with self.assertRaises(ValueError):writer.load_evidence(self.directory)
        path.unlink()
        with self.assertRaises((ValueError,FileNotFoundError)):writer.load_evidence(self.directory)

    def test_report_and_provenance_are_idempotent_and_differing_report_preserved(self):
        bundle=example(self.directory);destination=self.directory/"result.md"
        with patch.object(writer,"load_evidence",return_value=bundle):
            first=writer.write_report(self.directory,destination);second=writer.write_report(self.directory,destination)
            self.assertEqual(first,second);self.assertFalse(first["clinical_confirmation"])
            destination.write_text("Existing user text.",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"preserved"):writer.write_report(self.directory,destination)
            self.assertEqual(destination.read_text(),"Existing user text.")


if __name__=="__main__":unittest.main()
