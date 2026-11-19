"""Guard completed-study provenance, honest chronology and source tradeoff reporting."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from source_allocation_audit import derive_source_allocation
from test_source_allocation_audit import fixture
import write_source_allocation_report as writer


def metrics(fp):
    return {"sensitivity": 1., "specificity": (100-fp)/100, "precision": 10/(10+fp),
        "accuracy": (110-fp)/110, "balanced_accuracy": (1.+(100-fp)/100)/2,
        "pr_auc": .6, "roc_auc": .9, "confusion_matrix": [[100-fp,fp],[0,10]],
        "false_positives": fp, "false_negatives": 0}


def bundle(study):
    plan = {"hypothesis": "Recorded-lesion source mass may improve specificity."}
    gates = {"scoring_sensitivity_at_least_95_percent": True,
        "false_positives_reduced_at_least_20_percent": False,
        "no_additional_total_false_negatives": True,
        "overall_accuracy_strictly_higher": False, "balanced_accuracy_strictly_higher": False,
        "all_source_regression_limits_pass": False}
    comparison = {"passed": False, "gates": gates, "false_positive_reduction_fraction": -.5,
        "by_source": {"DERM12345": {"checks": {"recall_loss_at_most_3pp": True,
            "specificity_loss_at_most_3pp": False}}}}
    interval = {"lower_95": -.2, "upper_95": .01, "valid_replicates": 2000}
    thresholds = {"control": .1, "candidate": .2, "natural_reference": .03}
    report = {"seed": 42, "plan_fingerprint": writer.fingerprint(plan), "pilot_success": False,
        "thresholds": thresholds,
        "scoring": {arm: {"metrics": metrics(fp), "by_source": {"DERM12345": metrics(fp), "HAM10000": metrics(fp)}}
                    for arm, fp in (("control",20),("candidate",30),("natural_reference",15))},
        "comparisons": {ref: copy.deepcopy(comparison) for ref in ("control", "natural_reference")},
        "bootstrap": {"requested_replicates": 2000, "conditional_on_fitted_models": True,
            "comparisons": {ref: {key: copy.deepcopy(interval) for key in
                ("sensitivity_change","specificity_change","accuracy_change","balanced_accuracy_change","false_positive_reduction_fraction")}
                for ref in ("control","natural_reference")}}}
    arms = {}
    for arm in ("control", "candidate"):
        directory = study / f"seed_42/{arm}"
        selected = {"stage": "finetune", "epoch_one_based": 3, "score": .7, "sha256": "b"*64,
            "checkpoint": str(directory/"training/run_example/best_finetune_model.keras")}
        arms[arm] = {"directory": directory, "run": directory/"training/run_example", "reused": arm == "control",
            "selection": {"selected": selected, "candidates": [
                {"stage": "head", "epoch_one_based": 2, "score": .6, "sha256": "a"*64}, selected],
                "calibration_or_scoring_used": False},
            "history": [{"stage": stage, "epoch": epoch, "val_operating_score": .6+epoch*.01,
                "val_lesion_pr_auc": .4, "val_lesion_roc_auc": .8}
                for stage, epochs in (("head",2),("finetune",4)) for epoch in range(epochs)],
            "budgets": {stage: {"epochs": epochs,"microbatches": epochs*1000,
                "optimizer_updates": epochs*250,"optimizer_update_shortfall": 0,"image_draws": epochs*4000}
                for stage, epochs in (("head",2),("finetune",4))},
            "attempts": {"training": [{"started_at": "2026-11-06T17:00:00+00:00", "finished_at": "2026-11-06T17:30:00+00:00",
                "elapsed_seconds": 1800., "status": "complete"}]},
            "exposure": {"class_source": [{"source":"DERM12345","target":1,"draws":1326}]}}
    return {"study": study, "completion": {"status":"complete","completed_at":"2026-11-06T18:00:00+00:00"},
        "plan": plan, "result": {"decision":{"accepted":False},"completed_seeds":[42],"unattempted_seeds":[137,314],
            "independent_confirmation":False,"automatic_promotion":False},
        "audit": derive_source_allocation(fixture()), "pairs": {42:{"report":report,
            "policy":{"target":.975,"scored_labels_used":False,"thresholds":thresholds,
                "reused_control_scoring_predates_this_policy":True},"arms":arms}},
        "cohorts": [{"role":"scored","source":"DERM12345","images":110,"lesion_ids":110,"melanoma_ids":10,
            "groups":20,"known_positive_patients":3}],
        "verification": {"checks_performed":10,"artifact_hashes_checked":8,"completion_markers_checked":3},
        "software":None,"evidence_sha256":{}}


class SourceAllocationReportTests(unittest.TestCase):
    def setUp(self):
        directory = writer.ROOT/"artifacts/test_scratch"
        directory.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=directory)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_negative_report_contains_all_sources_gates_intervals_and_epochs(self):
        text = writer.render(bundle(self.root))
        self.assertIn("did not establish a robust development improvement",text)
        self.assertIn("pilot failed its original gates",text)
        self.assertIn("false positives reduced at least 20 percent",text)
        self.assertIn("| DERM12345 | Recorded-lesion source mass |",text)
        self.assertIn("| HAM10000 | Recorded-lesion source mass |",text)
        self.assertIn("[[70, 30], [0, 10]]",text)
        self.assertIn("Unattempted conditional seeds: 137, 314",text)
        self.assertIn("-20.00 to +1.00 pp",text)
        self.assertIn("| 42 | Recorded-lesion source mass | finetune | 4 |",text)

    def test_cached_control_and_post_outcome_hypothesis_are_explicit(self):
        text = writer.render(bundle(self.root))
        self.assertIn("hypothesis was formulated after previous development outcomes were known",text)
        self.assertIn("numerical source weights are derived deterministically from fitting metadata only",text)
        self.assertIn("not contemporaneous control retraining",text)
        self.assertIn("not newly blinded control inference",text)
        self.assertIn("before its scored inference",text)
        self.assertIn("does not make the repeatedly inspected scoring cohort fresh confirmation",text)
        self.assertIn("Newly executed recorded phase time totals 30.00 minutes",text)

    def test_concentration_and_identity_limits_are_not_hidden(self):
        data = bundle(self.root)
        text = writer.render(data)
        self.assertIn("Global effective patient units fall",text)
        self.assertIn("Global patient contributions are not equal or unchanged",text)
        self.assertIn("2 positive recorded IDs represent 1 known positive patients",text)
        self.assertIn("DERM lesion IDs are image proxies",text)
        self.assertIn("Both other sources receive less",text)
        self.assertIn("not correction of a proven software bug",text)
        self.assertIn("no genuinely eligible untouched",text.lower())
        self.assertIn(writer.RELEASE_SHA,text)
        self.assertIn(writer.NATURAL_SHA,text)
        self.assertIn("77,312 microbatches",text)

    def test_incomplete_or_reinterpreted_study_records_fail_closed(self):
        data = bundle(self.root)
        def validate(d):
            writer.validate_completed_records(d["completion"],d["plan"],d["result"],d["pairs"],d["audit"])
        validate(data)
        broken = []
        d = copy.deepcopy(data); d["completion"]["status"]="running"; broken.append(d)
        d = copy.deepcopy(data); d["pairs"][42]["report"]["plan_fingerprint"]="tampered"; broken.append(d)
        d = copy.deepcopy(data); d["pairs"][42]["policy"]["reused_control_scoring_predates_this_policy"]=False; broken.append(d)
        d = copy.deepcopy(data); d["pairs"][42]["policy"]["scored_labels_used"]=True; broken.append(d)
        d = copy.deepcopy(data); d["result"]["unattempted_seeds"]=[]; broken.append(d)
        d = copy.deepcopy(data); d["audit"]["training_only"]=False; broken.append(d)
        d = copy.deepcopy(data); d["result"]["independent_confirmation"]=True; broken.append(d)
        for d in broken:
            with self.assertRaises(ValueError): validate(d)

    def test_independent_verification_must_pass_and_bind_critical_records(self):
        target = self.root/"study_result.json"
        target.write_text('{"accepted":false}',encoding="utf-8")
        verification = {"status":"passed","issues":[],"checked_sha256":{str(target):writer.file_hash(target)}}
        path = self.root/"final_verification.json"
        path.write_text(json.dumps(verification),encoding="utf-8")
        reader = writer.VerifiedRecords(self.root)
        self.assertEqual(reader.json(target),{"accepted":False})
        target.write_text('{"accepted":true}',encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"changed after verification"): reader.json(target)
        other = self.root/"unverified.json"; other.write_text("{}")
        with self.assertRaisesRegex(ValueError,"not independently hash-verified"): reader.json(other)
        verification["status"]="failed"
        path.write_text(json.dumps(verification),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"must have passed"): writer.VerifiedRecords(self.root)

    def test_missing_final_verification_blocks_reporting(self):
        with self.assertRaises(FileNotFoundError): writer.load_evidence(self.root)

    def test_report_and_provenance_are_idempotent_and_differing_files_preserved(self):
        data = bundle(self.root)
        destination = self.root/"report.md"
        with patch.object(writer,"load_evidence",return_value=data):
            provenance = writer.write_report(self.root,destination)
            self.assertFalse(provenance["publication_or_promotion"])
            self.assertEqual(provenance["report_sha256"],writer.file_hash(destination))
            self.assertEqual(writer.write_report(self.root,destination),provenance)
            destination.write_text("preserve me",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"preserved"): writer.write_report(self.root,destination)
            self.assertEqual(destination.read_text(),"preserve me")

    def test_external_destination_and_provenance_changes_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"inside"):
            writer.write_report(self.root,writer.ROOT.parent/"outside.md")
        with patch.object(writer,"load_evidence",return_value=bundle(self.root)):
            destination = self.root/"report.md"
            writer.write_report(self.root,destination)
            (self.root/"report_provenance.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"provenance is preserved"):
                writer.write_report(self.root,destination)

    def test_windows_links_and_client_eastern_time(self):
        self.assertEqual(writer.file_link("Report","/mnt/c/Users/Example/archive/report.md"),
            "[Report](<C:/Users/Example/archive/report.md>)")
        self.assertEqual(writer.eastern("2026-11-06T18:00:00+00:00"),"2026-11-06T13:00:00-05:00")


if __name__ == "__main__":
    unittest.main()
