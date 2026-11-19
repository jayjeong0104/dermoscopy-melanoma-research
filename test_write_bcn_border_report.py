"""Report safeguards for scored and unscored border candidates."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import write_bcn_border_report as writer
from test_write_positive_tail_report import example as old_example,persist as old_persist

def example(study,scored=False):
    bundle=old_example(study,scored)
    bundle["audit"].update(support={"images":100,"recorded_lesions":40},
        feasibility={"changed_images":60,"changed_lesions":20,"mean_area_removed":.1,"maximum_area_removed":.36},
        associations={"diagnosis_standardized":[{"oof_fold":0,"standardized_fpr_change":.2,"supported_negatives":30}],
            "within_same_lesion":[{"target":0,"oof_fold":0,"paired_lesions":10,"mean_logit_change":.5,"median_logit_change":.4,"positive_change_fraction":.8}]})
    bundle["visual_review"]={"approved_for_bounded_research":True,"clinical_context_preservation_proven":False}
    report=bundle["pairs"][42]["report"]
    report["bcn_specificity_strictly_higher_vs_control"]=False if scored else None
    if scored:
        report["original_primary_gates_passed"]=False
        for arm,values in report["scoring"].items():
            values["by_source"]["BCN20000"]=deepcopy(values["by_source"]["DERM12345"])
    return bundle

def persist(bundle):
    old_persist(bundle)
    study=bundle["study"];added=[]
    for name,value in (("feasibility.csv","source,image_id\nBCN20000,I1\n"),("applicability.csv","source,image_id\nHAM10000,H1\n")):
        path=study/"audit"/name;path.write_text(value,encoding="utf-8");added.append(path)
    path=study/"audit/visual_review.json";path.write_text(json.dumps(bundle["visual_review"]),encoding="utf-8");added.append(path)
    path=study/"final_verification.json";record=json.loads(path.read_text())
    record["checked_sha256"].update({str(p.relative_to(writer.ROOT)):writer.file_hash(p) for p in added})
    path.write_text(json.dumps(record),encoding="utf-8")

class BorderReportTests(unittest.TestCase):
    def setUp(self):
        scratch=writer.ROOT/"artifacts/test_scratch";scratch.mkdir(exist_ok=True)
        self.temp=TemporaryDirectory(dir=scratch);self.output=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def test_unscored_inner_reject_has_no_invented_metrics(self):
        bundle=example(self.output);writer.validate_bundle(bundle);text=writer.render(bundle)
        self.assertIn("training-only rejection",text)
        self.assertIn("No calibration threshold, scored confusion matrix or outer metric",text)
        self.assertNotIn("| Arm | Sensitivity |",text)
        self.assertNotIn("Frozen thresholds:",text)
        self.assertIn("Unattempted seeds: 137, 314",text)

    def test_scored_report_contains_all_metrics_sources_confusion_and_uncertainty(self):
        bundle=example(self.output,True);writer.validate_bundle(bundle);text=writer.render(bundle)
        for value in ("| BCN20000 | Conservative border trim |","| HAM10000 | Conservative border trim |","| DERM12345 | Conservative border trim |",
            "[[70, 30], [0, 10]]","-20.00 to +1.00 pp","Added BCN specificity gate: fail",
            "Cached control scoring predates this policy","Source","AP","ROC AUC"):
            self.assertIn(value,text)

    def test_gate_cannot_claim_bcn_improvement_when_source_specificity_falls(self):
        bundle=example(self.output,True);bundle["pairs"][42]["report"]["bcn_specificity_strictly_higher_vs_control"]=True
        with self.assertRaisesRegex(ValueError,"BCN acceptance gate"):writer.validate_bundle(bundle)

    def test_visual_review_cannot_claim_clinical_preservation(self):
        bundle=example(self.output);bundle["visual_review"]["clinical_context_preservation_proven"]=True
        with self.assertRaisesRegex(ValueError,"Context review"):writer.validate_bundle(bundle)

    def test_unscored_result_cannot_invent_bcn_gate_or_scored_metrics(self):
        for key,value in (("bcn_specificity_strictly_higher_vs_control",False),("scoring",{}),("pilot_success",True)):
            bundle=example(self.output);bundle["pairs"][42]["report"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):writer.validate_bundle(bundle)

    def test_critical_evidence_is_hash_bound_and_mutations_rejected(self):
        bundle=example(self.output);persist(bundle)
        with patch.object(writer,"CONTROL_ORIGIN",bundle["pairs"][42]["arms"]["control"]["directory"]):
            loaded=writer.load_evidence(self.output)
            self.assertEqual(loaded["result"]["unscored_seeds"],[42])
            path=self.output/"audit/applicability.csv";path.write_text(path.read_text()+"\n")
            with self.assertRaises(ValueError):writer.load_evidence(self.output)

    def test_plan_changes_and_unauthorized_repeats_are_rejected(self):
        for mutation in ("plan","repeats"):
            bundle=example(self.output)
            if mutation=="plan":bundle["plan"]["hypothesis"]+=" changed"
            else:bundle["result"]["completed_seeds"]=[42,137,314]
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):writer.validate_bundle(bundle)

    def test_report_preserves_existing_differing_bytes(self):
        bundle=example(self.output)
        destination=self.output/"report.md"
        with patch.object(writer,"load_evidence",return_value=bundle):
            provenance=writer.write_report(self.output,destination)
            self.assertEqual(writer.file_hash(destination),provenance["report_sha256"])
            destination.write_text("preserved edit",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Existing differing"):writer.write_report(self.output,destination)

if __name__=="__main__":unittest.main()

