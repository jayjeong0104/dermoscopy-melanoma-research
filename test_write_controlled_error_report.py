"""Check outcome wording, source tradeoffs, evidence failures and report preservation."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from compare_model_runs import file_hash
from controlled_error_study import evaluate_candidate
from test_siim_diversity_evaluation import fixture
import write_controlled_error_report as writer


def bundle(study):
    cal, score = [frame.rename(columns={"siim": "candidate"}) for frame in fixture()]
    score["candidate"] = 1.
    report, _ = evaluate_candidate(cal, score, bootstrap_replicates=10)
    audit_source = {"source": "A", "false_positives": 100, "eligible_lookalike_false_positives": 80,
        "fraction": .8, "passes_concentration": True}
    audit_metric = {"fold": 0, "source": "A", "positive_ids": 20, "negative_ids": 200,
        "sensitivity": .95, "specificity": .5, "pr_auc_ap": .4, "roc_auc": .8}
    arm = {"run": study / "seed_42/control/training/run_example", "config": {},
        "selection": {"selected": {"stage": "head", "sha256": "a" * 64},
            "candidates": [{"stage": "head", "epoch_one_based": 2, "score": .7},
                           {"stage": "finetune", "epoch_one_based": 1, "score": .65}]},
        "budgets": {stage: {"epochs": epochs, "microbatches": epochs*1000,
            "optimizer_updates": epochs*250, "optimizer_update_shortfall": 0} for stage, epochs in (("head", 2), ("finetune", 4))},
        "exposure": {"class_source": [{"source": "A", "target": 0, "draws": 18000}]}, "attempts": {}}
    return {"study": study, "completion": {"completed_at": "2026-11-04T17:46:27+00:00"},
        "plan": {"hypothesis": "Training-only capped negatives may improve specificity."},
        "result": {"decision": {"accepted": False}, "completed_seeds": [42], "unattempted_seeds": [137, 314]},
        "audit": {"images_verified": 1000, "metrics_descriptive": {"lesion_ids": 500,
            "sensitivity": .9, "specificity": 350/450, "true_positive": 45, "positive_ids": 50, "false_negative": 5,
            "negative_ids": 450, "false_positive": 100},
            "by_diagnosis": {"NV": {"negative_ids": 360, "false_positive": 40},
                "BKL": {"negative_ids": 40, "false_positive": 40}},
            "weighted_lesions": 50, "hard_negative_gate": {"eligible_lookalike_false_positive_count": 80,
                "false_positive_count": 100, "eligible_lookalike_fraction": .8, "passes": True,
                "criteria": {"useful_ranking": True}, "source_concentration": [audit_source],
                "fold_source_metrics": [audit_metric]},
            "geometry": {"repeatability": {"high_dark": {"sources_consistent_both_folds": [], "passes_association_screen": False}}}},
        "audit_decision": {"rejected_alternatives": {"geometry": "No context preservation evidence."}},
        "audit_plan": {}, "audit_attempts": [], "baseline": {"checkpoint_sha256": "b" * 64},
        "software": {"checks": [{"name": "Study tests", "tests": 10, "passed": True, "log": "tests.log"}]},
        "pairs": {42: {"report": report, "arms": {"control": arm, "candidate": copy.deepcopy(arm)}}},
        "cohorts": [{"role": "scored", "source": "A", "images": 264, "lesion_ids": 264,
            "melanoma_ids": 64, "groups": 132, "known_positive_patients": None}],
        "evidence_sha256": {}}


class ControlledErrorReportTests(unittest.TestCase):
    def setUp(self):
        root = writer.ROOT / "artifacts/test_scratch"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_negative_result_reports_failed_gates_and_all_sources(self):
        text = writer.render(bundle(self.directory))
        self.assertIn("did not establish a robust development improvement", text)
        self.assertIn("pilot failed its original gates", text)
        self.assertIn("false positives reduced at least 20 percent", text)
        self.assertIn("| A | Capped hard negatives |", text)
        self.assertIn("| B | Capped hard negatives |", text)
        self.assertIn("Unattempted conditional seeds: 137, 314", text)
        self.assertIn("without independently rerunning", text)

    def test_report_distinguishes_old_failure_and_patient_weight_changes(self):
        text = writer.render(bundle(self.directory))
        self.assertIn("1,104 and 1,111", text)
        self.assertIn("patient allocations are not identical", text)
        self.assertIn("Labels were not changed", text)
        self.assertIn("no SIIM images", text)
        self.assertIn("published model is unchanged", text)
        self.assertNotIn("medically ready", text)

    def test_failed_study_hypothesis_is_not_rendered_as_an_established_finding(self):
        data = bundle(self.directory)
        data["plan"]["hypothesis"] = "Capped negative exposure improves specificity."
        text = writer.render(data)
        self.assertIn("Preregistered hypothesis (not established by this study): Capped negative exposure improves specificity.", text)
        self.assertNotIn("\n\nCapped negative exposure improves specificity.\n\n", text)
        self.assertIn("Recorded elapsed minutes", text)
        self.assertIn("Elapsed durations use time.monotonic(); start and finish timestamps use the wall clock", text)
        self.assertIn("neither is rewritten to force agreement", text)

    def test_audit_gate_pass_does_not_hide_melanoma_sensitivity_failure(self):
        text = writer.render(bundle(self.directory))
        self.assertIn("melanoma sensitivity was 90.00%", text)
        self.assertIn("45 of 50 melanoma IDs were detected and 5 were missed", text)
        self.assertIn("The audit did not meet the 95% melanoma sensitivity target", text)
        self.assertIn("not a declaration that the predictive-performance target was achieved", text)
        self.assertIn("The predefined audit gate passed", text)

    def test_error_volume_is_reported_with_prevalence_and_conditional_error_rates(self):
        text = writer.render(bundle(self.directory))
        self.assertIn("80 of 100 audit false positives (80.00%)", text)
        self.assertIn("400 of 450 non-melanoma IDs (88.89%)", text)
        self.assertIn("80/400 (20.00%), compared with 20/50 (40.00%)", text)
        self.assertIn("high-volume error target", text)
        self.assertIn("do not establish", text)
        self.assertIn("| NV | 360 | 40 | 11.11% |", text)
        self.assertIn("| BKL | 40 | 40 | 100.00% |", text)

    def test_source_denominators_are_derived_from_saved_lesion_rows(self):
        audit = bundle(self.directory)["audit"]
        rows = []
        for source, diagnosis, count, errors in (("A", "NV", 180, 20), ("B", "NV", 180, 20),
                ("A", "BKL", 40, 40), ("B", "BCC", 50, 20)):
            rows.extend({"source": source, "lesion_id": f"{source}-{diagnosis}-{i}", "target": 0,
                "diagnosis": diagnosis, "false_positive": i < errors} for i in range(count))
        context = writer.audit_denominator_context(audit, pd.DataFrame(rows))
        self.assertEqual(context["selected_negative_ids"], 400)
        self.assertEqual(context["other_negative_ids"], 50)
        a, b = context["by_source"]
        self.assertEqual(a["selected_negative_ids"], 220)
        self.assertEqual(a["selected_false_positives"], 60)
        self.assertIsNone(a["other_false_positive_rate"])
        self.assertEqual(b["other_false_positive_rate"], .4)
        data = bundle(self.directory)
        data["audit_denominators"] = context
        self.assertIn("| A | 220/220 (100.00%) |", writer.render(data))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            writer.audit_denominator_context(audit, pd.DataFrame(rows[:-1]))

    def test_inconsistent_audit_denominators_are_rejected(self):
        audit = copy.deepcopy(bundle(self.directory)["audit"])
        audit["by_diagnosis"]["NV"]["false_positive"] = 41
        with self.assertRaisesRegex(ValueError, "gate counts"):
            writer.audit_denominator_context(audit)

    def test_point_metric_recomputation_rejects_changes(self):
        writer.assert_equivalent({"x": .1, "gates": [True]}, {"x": .1 + 1e-14, "gates": [True]})
        for value in ({"x": .11, "gates": [True]}, {"x": .1, "gates": [False]}, {"x": .1}):
            with self.assertRaises(ValueError):
                writer.assert_equivalent(value, {"x": .1, "gates": [True]})

    def test_missing_completed_study_refuses_reporting(self):
        with self.assertRaises(FileNotFoundError):
            writer.load_evidence(self.directory)

    def test_local_report_is_idempotent_and_rejects_overwrite(self):
        data = bundle(self.directory)
        destination = self.directory / "report.md"
        with patch.object(writer, "load_evidence", return_value=data):
            writer.write_report(self.directory, destination)
            digest = file_hash(destination)
            writer.write_report(self.directory, destination)
            self.assertEqual(file_hash(destination), digest)
            provenance = writer.read_json(self.directory / "report_provenance.json")
            self.assertEqual(provenance["report_sha256"], digest)
            self.assertFalse(provenance["publication_or_promotion"])
            destination.write_text("preserve me")
            with self.assertRaisesRegex(ValueError, "preserve"):
                writer.write_report(self.directory, destination)
            self.assertEqual(destination.read_text(), "preserve me")

    def test_external_destination_is_rejected_before_write(self):
        with patch.object(writer, "load_evidence", return_value=bundle(self.directory)):
            with self.assertRaisesRegex(ValueError, "inside"):
                writer.write_report(self.directory, writer.ROOT.parent / "outside-report.md")

    def test_eastern_time_uses_client_timezone_with_dst(self):
        self.assertEqual(writer.eastern("2026-11-04T17:46:27+00:00"), "2026-11-04T12:46:27-05:00")
        self.assertEqual(writer.eastern("2026-07-04T17:46:27+00:00"), "2026-07-04T13:46:27-04:00")


if __name__ == "__main__":
    unittest.main()
