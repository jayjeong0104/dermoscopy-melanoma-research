"""Guard unchanged evaluation, complete matched draws, and frozen recipe bindings."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bcn_aux_weight_study as study
from controlled_sampling import make_policy, derive_base_source_weights
from foundation_common import save_json, fingerprint
from test_positive_tail_study import fitting_frame


def report(original=True, before=.5, after=.6):
    return {"pilot_success": original, "scoring": {
        arm: {"by_source": {"BCN20000": {"specificity": value}}}
        for arm, value in (("control", before), ("candidate", after))}}


class BcnAuxWeightStudyTests(unittest.TestCase):
    def test_only_auxiliary_loss_argument_changes(self):
        control = study.training_arguments(Path("run"), "control", 42)
        candidate = study.training_arguments(Path("run"), "candidate", 42)
        def normalized(args):
            return [str(v).replace("control", "arm").replace("candidate", "arm") for v in args]
        left, right = normalized(control), normalized(candidate)
        weight = left.index("--diagnosis-loss-weight") + 1
        self.assertEqual(float(left[weight]), .25)
        self.assertEqual(float(right[weight]), .5)
        right[weight] = left[weight]
        self.assertEqual(left, right)

    def test_original_negative_removal_gate_must_be_preserved(self):
        evidence = {"status": "complete", "training_only": True, "optimizer_steps": 0,
            "auxiliary_ablation_relevance_gate_passed": True}
        with patch.object(study, "verify_marker", return_value={"scored_or_calibration_data_used": False}), patch.object(study, "read_json", return_value=evidence):
            with self.assertRaisesRegex(ValueError, "failed auxiliary-removal gate"):
                study.audit_evidence(Path("unused"))

    def test_missing_positive_alignment_cannot_justify_increase(self):
        evidence = {"status": "complete", "training_only": True, "optimizer_steps": 0,
            "auxiliary_ablation_relevance_gate_passed": False,
            "groups": [{"fold": 0, "stratum": "FP", "diagnosis": "ALL",
                "feature": {"mean_q": -.1}, "projection_parameters": {"mean_q": .1}}]}
        with patch.object(study, "verify_marker", return_value={"scored_or_calibration_data_used": False}), patch.object(study, "read_json", return_value=evidence):
            with self.assertRaisesRegex(ValueError, "rationale does not match"):
                study.audit_evidence(Path("unused"))

    def test_completed_pair_from_another_plan_is_rejected_before_resume(self):
        with TemporaryDirectory(dir=study.ROOT/"artifacts") as temp:
            output = Path(temp); pair = output/"seed_137"
            save_json(pair/"report.json", {"seed": 137, "plan_fingerprint": fingerprint({"other": True})})
            save_json(pair/"pair_complete.json", {"outputs_sha256": {"report.json": study.file_hash(pair/"report.json")}})
            with patch.object(study, "check_frozen"), patch.object(study, "train_arm") as train:
                with self.assertRaisesRegex(ValueError, "different seed or frozen plan"):
                    study.run_pair(output, {"current": True}, 137)
            train.assert_not_called()

    def test_bcn_gain_cannot_override_original_sensitivity_or_other_gates(self):
        result = study.add_bcn_gate(report(original=False))
        self.assertTrue(result["bcn_specificity_strictly_higher_vs_control"])
        self.assertFalse(result["original_primary_gates_passed"])
        self.assertFalse(result["pilot_success"])

    def test_original_pass_requires_strict_finite_bcn_gain(self):
        for after in (.5, .4, None, float("nan")):
            with self.subTest(after=after):
                result = study.add_bcn_gate(report(after=after))
                self.assertTrue(result["original_primary_gates_passed"])
                self.assertFalse(result["pilot_success"])
        self.assertTrue(study.add_bcn_gate(report())["pilot_success"])

    def test_repeat_rule_requires_every_bcn_gain_and_original_robust_gates(self):
        reports = {seed: {"bcn_specificity_strictly_higher_vs_control": True} for seed in study.SEEDS}
        with patch.object(study, "summarize_repeats", return_value={"robust_development_success": True}):
            self.assertTrue(study.repeated_decision(reports)["accepted"])
            reports[137]["bcn_specificity_strictly_higher_vs_control"] = False
            self.assertFalse(study.repeated_decision(reports)["robust_development_success"])
        reports[137]["bcn_specificity_strictly_higher_vs_control"] = True
        with patch.object(study, "summarize_repeats", return_value={"robust_development_success": False}):
            self.assertFalse(study.repeated_decision(reports)["accepted"])

    def test_identical_v1_policies_and_every_draw_are_required(self):
        frame = fitting_frame()
        policy = make_policy(frame, derive_base_source_weights(frame), seed=42, metadata_age_median=55.)
        with TemporaryDirectory() as temp:
            left, right = Path(temp)/"control.json", Path(temp)/"candidate.json"
            save_json(left, policy); save_json(right, policy)
            self.assertTrue(study.same_sampling(frame, left, right)["all_draws_identical"])
            changed = deepcopy(policy)
            changed["stages"]["head"]["draw_indices"][0] += 1
            save_json(right, changed)
            with self.assertRaisesRegex(ValueError, "complete sampling policy"):
                study.same_sampling(frame, left, right)

    def test_saved_plan_fingerprint_uses_producer_serialization(self):
        from verify_source_allocation_study import object_sha
        plan = {"arguments": {"42": {"candidate": ["--seed", "42"]}}, "policy": {"margin": .02}}
        saved = json.loads(json.dumps(plan, indent=2))
        self.assertEqual(fingerprint(plan), fingerprint(saved))
        self.assertNotEqual(fingerprint(plan), object_sha(saved))

    def test_candidate_inference_must_match_training_and_plan_recipe(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); run = root/"run"; out = root/"out"
            plan = {"auxiliary_treatment": "double_auxiliary_loss_v1",
                "diagnosis_loss_weights": {"control": .25, "candidate": .5}}
            config = {"diagnosis_loss_weight": .5}
            save_json(run/"run_config.json", config)
            save_json(out/"inference_plan.json", {"run_config_sha256": study.file_hash(run/"run_config.json")})
            with patch.object(study.legacy, "verify_inference", return_value={"complete": True}):
                self.assertEqual(study.verify_inference(out, run, root/"manifest", {}, "candidate", plan), {"complete": True})
                wrong = dict(config, auxiliary_treatment="unexpected_adapter")
                save_json(run/"run_config.json", wrong)
                save_json(out/"inference_plan.json", {"run_config_sha256": study.file_hash(run/"run_config.json")})
                with self.assertRaisesRegex(ValueError, "original trainer without an adapter"):
                    study.verify_inference(out, run, root/"manifest", {}, "candidate", plan)
                with self.assertRaisesRegex(ValueError, "wrong supervised auxiliary loss"):
                    study.verify_inference(out, run, root/"manifest", {}, "control", plan)

    def test_inner_rejection_never_runs_calibration_or_scoring(self):
        with TemporaryDirectory(dir=study.ROOT/"artifacts") as temp:
            output = Path(temp); pair = output/"seed_137"
            runs = {}
            for arm in ("control", "candidate"):
                directory = pair/arm; run = directory/"training/run_fixture"; runs[arm] = run
                save_json(run/"model_initialization.json", {"weights": "same"})
                save_json(run/"metadata_schema.json", {"age_median": 55})
                save_json(directory/"selection.json", {"selected": "fixture"})
                save_json(directory/"training_complete.json", {"fixture": True})
            gate = {"passed": False, "control_score": .6, "candidate_score": .59}
            def inner(directory, record):
                save_json(directory/"inner_selection_gate.json", gate)
                return gate
            with patch.object(study, "check_frozen"), patch.object(study, "train_arm", side_effect=lambda o,p,s,a:runs[a]), \
                    patch.object(study.shared, "inner_selection_gate", side_effect=inner), \
                    patch.object(study, "child_run") as child, patch.object(study, "verify_inference") as inference:
                result = study.run_pair(output, {"frozen": True}, 137)
            self.assertFalse(result["pilot_success"])
            self.assertTrue(result["outer_evaluation_skipped"])
            self.assertIsNone(result["bcn_specificity_strictly_higher_vs_control"])
            self.assertEqual(result["comparisons"], {})
            child.assert_not_called(); inference.assert_not_called()
            self.assertFalse(any(pair.glob("*/calibration")))
            self.assertFalse(any(pair.glob("*/scoring")))


if __name__ == "__main__":
    unittest.main()
