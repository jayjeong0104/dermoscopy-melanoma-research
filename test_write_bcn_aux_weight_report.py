"""Reporting checks for bounded increased-auxiliary results and fitting-only evidence."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import write_bcn_aux_weight_report as writer
from test_write_positive_tail_report import example as old_example, persist as old_persist


def example(study, scored=False):
    bundle = old_example(study, scored)
    bundle["plan"].update(hypothesis="A fitting-only gradient diagnostic motivates one auxiliary-loss increase.",
        auxiliary_treatment="double_auxiliary_loss_v1", diagnosis_loss_weights={"control": .25, "candidate": .5})
    bundle["audit"].update(auxiliary_treatment="double_auxiliary_loss_v1", original_auxiliary_removal_gate_passed=False,
        intervention_selected_after_fitting_audit=True, candidate_justification="post_audit_local_alignment")
    bundle["support"] = {"melanoma": 173, "non_melanoma": 2296, "by_source_support_only": {"BCN20000": {"melanoma": 173, "non_melanoma": 2296}}}
    pair = bundle["pairs"][42]
    for arm, record in pair["arms"].items():
        tn = 1492 if arm == "control" else (1600 if scored else 1471)
        specificity = tn / 2296; selected = record["selection"]["selected"]; selected["score"] = specificity
        record["config"] = {"diagnosis_loss_weight": .5 if arm == "candidate" else .25}
        for row in record["history"]:
            row.update(val_lesion_recall=165 / 173, val_lesion_specificity=specificity,
                val_lesion_precision=165 / (165 + 2296 - tn))
            if row["stage"] == selected["stage"] and int(row["epoch"]) + 1 == selected["epoch_one_based"]: row["val_operating_score"] = specificity
        pair["gate"][arm + "_score"] = specificity
    pair["report"]["plan_fingerprint"] = writer.fingerprint(bundle["plan"])
    pair["report"]["bcn_specificity_strictly_higher_vs_control"] = False if scored else None
    if scored:
        pair["report"]["original_primary_gates_passed"] = False
        for values in pair["report"]["scoring"].values(): values["by_source"]["BCN20000"] = deepcopy(values["by_source"]["DERM12345"])
    summary = dict(n=20, multiview=15, all_views_positive=16, majority_positive=18, mixed_view_predictions=4)
    bundle["remaining"] = {"BCN_FP_diagnosis_counts": {"NV": 12, "BCC": 8}, "BCN_nonheavy_FP_diagnosis_counts": {"NV": 8, "BCC": 6},
        "BCN_FP_multiview_summary": summary, "BCN_nonheavy_FP_multiview_summary": summary}
    values = dict(count=4, valid_count=4, mean_cosine=.17, median_cosine=.17, mean_q=.064, median_q=.064, conflict_fraction=.25, reversal_fraction=0.)
    bundle["gradient"] = {"status": "complete", "training_only": True, "optimizer_steps": 0, "auxiliary_ablation_relevance_gate_passed": False,
        "groups": [dict(fold=fold, stratum="FP", diagnosis="ALL", feature=deepcopy(values), projection_parameters=deepcopy(values)) for fold in (0, 1)],
        "limits": ["Inference-mode local proxy; no global causal inference."]}
    negative = dict(values, mean_q=-.4918, conflict_fraction=.6596, reversal_fraction=.1277)
    bundle["gradient"]["groups"].append(dict(fold=0, stratum="TN", diagnosis="ALL", feature=deepcopy(negative), projection_parameters=deepcopy(negative)))
    bundle["gradient_plan"] = {"relevance_gate": "Both folds: mean q<0 and conflict fraction>0.5."}
    bundle["software"] = {"checks": [{"name": "CPU checks", "tests": 8, "passed": True, "log": "checks.log"}],
        "logs_sha256": {}, "attempt_records_sha256": {}}
    return bundle


def persist(bundle):
    study = bundle["study"]; linked = []
    for name, value in (("remaining_audit", bundle["remaining"]), ("gradient_audit", bundle["gradient"]),
            ("gradient_plan", bundle["gradient_plan"]), ("gradient_marker", {"status": "complete"})):
        path = study / "audit" / (name + ".json"); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8"); linked.append(path)
        bundle["audit"][name + "_path"] = str(path); bundle["audit"][name + "_sha256"] = writer.file_hash(path)
    old_persist(bundle)
    path = study / "data/model_selection_manifest.csv"; path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=["source", "lesion_id", "target", "study_role"]); csv_writer.writeheader()
        for i in range(2469): csv_writer.writerow(dict(source="BCN20000", lesion_id=f"L{i}", target=int(i < 173), study_role="model_selection"))
    linked.append(path)
    path = study / "checks.log"; path.write_text("8 tests passed", encoding="utf-8"); linked.append(path)
    bundle["software"]["logs_sha256"]["checks.log"] = writer.file_hash(path)
    path = study / "software_verification.json"; path.write_text(json.dumps(bundle["software"]), encoding="utf-8"); linked.append(path)
    path = study / "final_verification.json"; record = json.loads(path.read_text(encoding="utf-8"))
    record["checked_sha256"].update({str(item.relative_to(writer.ROOT)): writer.file_hash(item) for item in linked})
    path.write_text(json.dumps(record), encoding="utf-8")


class AuxiliaryWeightReportTests(unittest.TestCase):
    def setUp(self):
        scratch = writer.ROOT / "artifacts/test_scratch"; scratch.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=scratch); self.output = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def test_inner_reject_reports_exact_descriptive_counts_but_no_outer_metrics(self):
        bundle = example(self.output); writer.validate_bundle(bundle); text = writer.render(bundle)
        for expected in ("[[1492, 804], [8, 165]]", "[[1471, 825], [8, 165]]", "95.38%", "No outer bootstrap was run",
                "selection-biased", "The zero-weight proposal was rejected before training", "not a separately calibrated sensitivity claim", "Unattempted seeds: 137, 314"):
            self.assertIn(expected, text)
        self.assertNotIn("separately calibrated development scoring", text)
        self.assertNotIn("Frozen thresholds:", text)
        self.assertNotIn("calibration predictions", text)
        self.assertIn("| 0 | TN | projection_parameters |", text)
        self.assertIn("-0.4918", text)
        self.assertIn("Increasing auxiliary strength may create new false positives", text)

    def test_scored_result_contains_sources_all_metrics_and_conditional_intervals(self):
        bundle = example(self.output, True); writer.validate_bundle(bundle); text = writer.render(bundle)
        for expected in ("Source: BCN20000", "Source: HAM10000", "Source: DERM12345", "PR-AUC is average precision",
                "-20.00 to +1.00 pp", "Added BCN specificity gate: fail", "Frozen thresholds:", "For scored pairs only"):
            self.assertIn(expected, text)
        self.assertNotIn("No outer bootstrap was run", text)

    def test_rejects_unjustified_gradient_or_wrong_auxiliary_recipe(self):
        for kind in ("gradient", "weight", "wrapper", "evidence", "updates"):
            bundle = example(self.output)
            if kind == "gradient": bundle["gradient"]["auxiliary_ablation_relevance_gate_passed"] = True
            elif kind == "weight": bundle["pairs"][42]["arms"]["candidate"]["config"]["diagnosis_loss_weight"] = .25
            elif kind == "wrapper": bundle["pairs"][42]["arms"]["candidate"]["config"]["auxiliary_training_wrapper_sha256"] = "changed"
            elif kind == "updates": bundle["gradient"]["optimizer_steps"] = 1
            else: bundle["audit"]["intervention_selected_after_fitting_audit"] = False
            with self.subTest(kind=kind), self.assertRaises(ValueError): writer.validate_bundle(bundle)

    def test_inner_counts_require_exact_support_logged_precision_and_unique_epoch(self):
        for kind in ("precision", "support", "duplicate", "selected"):
            bundle = example(self.output); record = bundle["pairs"][42]["arms"]["candidate"]
            row = next(row for row in record["history"] if row["stage"] == "finetune" and row["epoch"] == 2)
            if kind == "precision": row["val_lesion_precision"] = .9
            elif kind == "support": bundle["support"]["non_melanoma"] = 2200
            elif kind == "selected": record["selection"]["selected"]["score"] += .1
            else: record["history"].append(deepcopy(row))
            with self.subTest(kind=kind), self.assertRaises(ValueError): writer.inner_metrics(record, bundle["support"])

    def test_original_failed_gate_and_post_audit_selection_cannot_be_rewritten(self):
        for key, value in (("original_auxiliary_removal_gate_passed", True),
                ("candidate_justification", "preregistered_success"), ("auxiliary_treatment", "zero_auxiliary_loss_v1")):
            bundle = example(self.output); bundle["audit"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "misrepresented"):
                writer.validate_bundle(bundle)

    def test_unscored_cannot_claim_bcn_gain_outer_metrics_or_repeat_acceptance(self):
        for key, value in (("bcn_specificity_strictly_higher_vs_control", True), ("scoring", {}), ("bootstrap", {}), ("pilot_success", True)):
            bundle = example(self.output); bundle["pairs"][42]["report"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): writer.validate_bundle(bundle)
        bundle = example(self.output); bundle["result"]["decision"]["accepted"] = True
        with self.assertRaises(ValueError): writer.validate_bundle(bundle)

    def test_checked_audit_manifest_and_training_history_are_bound(self):
        bundle = example(self.output); persist(bundle)
        with patch.object(writer, "CONTROL_ORIGIN", bundle["pairs"][42]["arms"]["control"]["directory"]):
            loaded = writer.load_evidence(self.output)
            self.assertEqual(loaded["support"]["melanoma"], 173)
            for path in (self.output / "audit/gradient_audit.json", self.output / "data/model_selection_manifest.csv",
                    bundle["pairs"][42]["arms"]["candidate"]["run"] / "training_history.csv"):
                original = path.read_bytes(); path.write_bytes(original + b"\n")
                with self.subTest(path=path.name), self.assertRaises(ValueError): writer.load_evidence(self.output)
                path.write_bytes(original)

    def test_loader_rejects_unreferenced_outer_files_after_inner_failure(self):
        bundle = example(self.output); persist(bundle)
        (bundle["pairs"][42]["arms"]["candidate"]["directory"] / "scoring").mkdir()
        with patch.object(writer, "CONTROL_ORIGIN", bundle["pairs"][42]["arms"]["control"]["directory"]), self.assertRaisesRegex(ValueError, "fresh outer"):
            writer.load_evidence(self.output)

    def test_report_provenance_is_idempotent_and_preserves_existing_differing_bytes(self):
        bundle = example(self.output); destination = self.output / "report.md"
        with patch.object(writer, "load_evidence", return_value=bundle):
            first = writer.write_report(self.output, destination); second = writer.write_report(self.output, destination)
            self.assertEqual(first, second); self.assertEqual(writer.file_hash(destination), first["report_sha256"])
            self.assertEqual(first["descriptive_inner_results"]["42"]["candidate"]["confusion_matrix"], [[1471, 825], [8, 165]])
            destination.write_text("User-preserved report", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserved"): writer.write_report(self.output, destination)


if __name__ == "__main__": unittest.main()
