"""Protect the audit boundary, matched recipe, exact evaluation, and frozen thresholds."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import controlled_error_study as study
from compare_model_runs import file_hash
from foundation_common import save_json
from siim_diversity_evaluation import evaluate_siim_study, summarize_repeats
from test_siim_diversity_evaluation import fixture


class ControlledErrorStudyTests(unittest.TestCase):
    def setUp(self):
        scratch = study.ROOT / "artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_audit(self):
        directory = self.directory / "audit"
        directory.mkdir()
        weights = directory / "hard_negative_weights.csv"
        weights.write_text("source,lesion_id,split_group_id,target,weight\nA,l,g,0,2\n")
        save_json(directory / "audit_complete.json", {"status": "complete",
            "outputs_sha256": {weights.name: file_hash(weights)}})
        decision = {"candidate_kind": "capped_hard_negative", "hypothesis": "Learn verified difficult negatives.",
            "single_changed_factor": "Capped within-source negative allocation.",
            "audit_complete_sha256": file_hash(directory / "audit_complete.json"),
            "weights_file": weights.name, "weights_sha256": file_hash(weights), "allowed_diagnoses": ["NV", "BKL"],
            "training_only": True, "scored_or_calibration_data_used": False, "audit_candidate_gate_passed": True}
        save_json(directory / "audit_decision.json", decision)
        return decision, weights

    def test_matched_training_only_changes_sampling_and_output(self):
        def options(arguments):
            return {value: (arguments[i+1] if i+1 < len(arguments) and not arguments[i+1].startswith("--") else True)
                for i, value in enumerate(arguments) if value.startswith("--")}
        control, candidate = [options(study.training_arguments(self.directory, arm, 42))
            for arm in ("control", "candidate")]
        for flag in ("--output-root", "--sampling-policy-file"):
            self.assertNotEqual(control.pop(flag), candidate.pop(flag))
        self.assertEqual(control, candidate)
        self.assertEqual(control["--manifest"], str(self.directory / "data/base_training_manifest.csv"))
        self.assertEqual(control["--validation-fold"], "5")
        self.assertEqual(control["--finalization-mode"], "none")
        self.assertEqual(control["--weights"], "imagenet")
        self.assertNotIn("--warm-start-model", control)

    def test_decision_requires_completed_bound_training_only_audit(self):
        decision, weights = self.write_audit()
        self.assertEqual(study.audit_decision(self.directory), (decision, weights))
        for key, value in (("training_only", False), ("scored_or_calibration_data_used", True),
                           ("audit_candidate_gate_passed", False)):
            changed = {**decision, key: value}
            save_json(self.directory / "audit/audit_decision.json", changed)
            with self.assertRaisesRegex(ValueError, "training-only"):
                study.audit_decision(self.directory)

    def test_changed_weights_and_missing_completion_fail_closed(self):
        _, weights = self.write_audit()
        weights.write_text("tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            study.audit_decision(self.directory)

    def test_unsupported_intervention_is_not_silently_substituted(self):
        decision, _ = self.write_audit()
        save_json(self.directory / "audit/audit_decision.json", {**decision, "candidate_kind": "crop"})
        with self.assertRaisesRegex(ValueError, "only"):
            study.audit_decision(self.directory)

    def test_evaluator_alias_has_identical_thresholds_gates_metrics_and_bootstrap(self):
        calibration, scoring = fixture()
        expected, decisions = evaluate_siim_study(calibration, scoring, bootstrap_replicates=20, bootstrap_seed=19)
        actual, actual_decisions = study.evaluate_candidate(calibration.rename(columns={"siim": "candidate"}),
            scoring.rename(columns={"siim": "candidate"}), bootstrap_replicates=20, bootstrap_seed=19)
        actual.pop("evaluator_candidate_alias")
        self.assertEqual(actual, study.rename_evaluator_arm(expected))
        decisions["arm"] = decisions.arm.replace({"siim": "candidate"})
        pd.testing.assert_frame_equal(actual_decisions, decisions)
        self.assertEqual(set(actual["thresholds"]), set(study.ARMS))
        self.assertEqual(actual["calibration_recall_target"], .975)
        self.assertEqual(actual["scoring_sensitivity_target"], .95)

    def test_extra_miss_fails_even_with_sensitivity_above95(self):
        calibration, scoring = [frame.rename(columns={"siim": "candidate"}) for frame in fixture()]
        scoring.loc[0, "candidate"] = .1
        report, _ = study.evaluate_candidate(calibration, scoring, bootstrap_replicates=10)
        self.assertGreater(report["scoring"]["candidate"]["metrics"]["sensitivity"], .95)
        self.assertFalse(report["comparisons"]["control"]["gates"]["no_additional_total_false_negatives"])
        self.assertFalse(report["pilot_success"])

    def test_repeat_summary_accepts_alias_without_changing_rules(self):
        calibration, scoring = [frame.rename(columns={"siim": "candidate"}) for frame in fixture()]
        report, _ = study.evaluate_candidate(calibration, scoring, bootstrap_replicates=10)
        result = summarize_repeats({seed: copy.deepcopy(report) for seed in study.SEEDS})
        self.assertTrue(result["pilot_authorized_repeats"])
        self.assertFalse(result["independent_confirmation"])
        with self.assertRaises(ValueError):
            summarize_repeats({42: report})

    def test_copy_preserves_existing_artifacts_and_rejects_mutations(self):
        source, destination = self.directory / "source", self.directory / "copy"
        source.write_bytes(b"verified")
        expected = file_hash(source)
        study.verified_copy(source, destination, expected)
        study.verified_copy(source, destination, expected)
        destination.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Copied artifact changed"):
            study.verified_copy(source, destination, expected)
        self.assertEqual(source.read_bytes(), b"verified")

    def test_threshold_freeze_and_scoring_binding_preserve_timestamp_on_resume(self):
        manifest = self.directory / "calibration.csv"
        manifest.write_text("bound identities")
        thresholds = dict.fromkeys(study.ARMS, .2)
        with patch.object(study, "now", return_value="2026-11-04T23:00:00+00:00"):
            first = study.freeze_operating_policy(self.directory, manifest, thresholds)
        with patch.object(study, "now", return_value="2026-11-04T23:01:00+00:00"):
            again = study.freeze_operating_policy(self.directory, manifest, thresholds)
            binding = study.bind_scoring_policy(self.directory, "candidate")
        self.assertEqual(first, again)
        self.assertEqual(binding["frozen_at"], first["frozen_at"])
        self.assertEqual(binding["bound_at"], "2026-11-04T23:01:00+00:00")
        self.assertEqual(binding["policy_sha256"], file_hash(self.directory / "frozen_operating_policy.json"))
        self.assertEqual(binding, study.bind_scoring_policy(self.directory, "candidate"))
        with self.assertRaisesRegex(ValueError, "Frozen"):
            study.freeze_operating_policy(self.directory, manifest, {**thresholds, "candidate": .3})

    def test_scoring_cannot_retroactively_create_missing_policy_binding(self):
        manifest = self.directory / "calibration.csv"
        manifest.write_text("bound identities")
        study.freeze_operating_policy(self.directory, manifest, dict.fromkeys(study.ARMS, .2))
        directory = self.directory / "candidate/scoring"
        directory.mkdir(parents=True)
        (directory / "inference_complete.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "pre-inference"):
            study.bind_scoring_policy(self.directory, "candidate")


if __name__ == "__main__":
    unittest.main()
