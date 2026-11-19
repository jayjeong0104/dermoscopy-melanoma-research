"""Bounded extension, original LR policy, and prospective fallback gates."""
import copy
from pathlib import Path
import tempfile
import sys
import types
import unittest
from unittest.mock import patch

import pandas as pd

import budget_extension_study as study
import train_budget_extension as wrapper
from controlled_sampling import derive_base_source_weights, make_policy
from budget_extension_sampling import make_extended_policy
from compare_model_runs import file_hash
from foundation_common import save_json


def fitting_frame():
    rows = []
    for source in ("A", "B"):
        for target in (0, 1):
            for index in range(3):
                identity = f"{source}_{target}_{index}"
                rows.append({"source": source, "image_id": identity, "lesion_id": identity,
                    "patient_id": identity, "split_group_id": identity, "target": target,
                    "diagnosis": "MEL" if target else "NV", "diagnosis_label_available": 1,
                    "sha256": identity, "image_path": identity + ".jpg", "width": 600, "height": 450,
                    "study_role": "fit", "original_fold": 2, "age_approx": 55})
    return pd.DataFrame(rows)


class Plateau:
    def __init__(self, patience=6):
        self.patience = patience
        self.monitor, self.mode, self.factor, self.min_lr = "val_operating_score", "max", .4, 1e-7


class BudgetExtensionStudyTests(unittest.TestCase):
    def setUp(self):
        scratch = study.ROOT / "artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def policies(self):
        frame = fitting_frame()
        weights = derive_base_source_weights(frame)
        return make_policy(frame, weights, seed=42, metadata_age_median=55.), make_extended_policy(
            frame, weights, seed=42, metadata_age_median=55.)

    def test_original_training_prefix_and_distribution_are_preserved(self):
        before, after = self.policies()
        result = study.verify_budget_prefix(before, after)
        self.assertTrue(result["head_identical"])
        self.assertTrue(result["first_16000_fine_draws_identical"])
        self.assertEqual(result["appended_fine_draws"], 32000)
        self.assertEqual(after["stages"]["finetune"]["epochs"], 12)

    def test_prefix_or_distribution_mutation_is_rejected(self):
        before, after = self.policies()
        bad = copy.deepcopy(after)
        bad["stages"]["finetune"]["draw_indices"][0] += 1
        with self.assertRaisesRegex(ValueError, "prefix"):
            study.verify_budget_prefix(before, bad)
        bad = copy.deepcopy(after)
        bad["metadata_age_median"] = 56.
        with self.assertRaisesRegex(ValueError, "distribution"):
            study.verify_budget_prefix(before, bad)

    def test_arguments_change_only_fine_budget_and_artifact_paths(self):
        control, candidate = [study.argument_map(study.training_arguments(self.directory, arm, 42))
            for arm in ("control", "candidate")]
        self.assertEqual(control.pop("--fine-tune-epochs"), "4")
        self.assertEqual(candidate.pop("--fine-tune-epochs"), "12")
        for key in ("--output-root", "--sampling-policy-file"):
            self.assertNotEqual(control.pop(key), candidate.pop(key))
        self.assertEqual(control, candidate)
        self.assertEqual(control["--weights"], "imagenet")
        self.assertNotIn("--warm-start-model", control)
        self.assertEqual(control["--finalization-mode"], "none")

    def test_callback_wrapper_fixes_original_lr_rule_and_records_actual_values(self):
        for stage, early, expected in (("head", 3, 1), ("finetune", 12, 2)):
            callback = Plateau()
            returned = wrapper.configure_callbacks([callback], self.directory, stage, early, Plateau)
            self.assertIs(returned[0], callback)
            self.assertEqual(callback.patience, expected)
        policy = study.verify_callback_policy(self.directory, 12)
        self.assertEqual(policy["stages"]["finetune"]["early_stopping_patience"], 12)
        with self.assertRaisesRegex(ValueError, "differs"):
            study.verify_callback_policy(self.directory, 4)

    def test_callback_resume_cannot_change_policy_or_accept_other_controllers(self):
        wrapper.configure_callbacks([Plateau()], self.directory, "finetune", 12, Plateau)
        with self.assertRaisesRegex(ValueError, "resume"):
            wrapper.configure_callbacks([Plateau()], self.directory, "finetune", 5, Plateau)
        with self.assertRaisesRegex(ValueError, "Exactly one"):
            wrapper.configure_callbacks([], self.directory, "head", 3, Plateau)
        wrong = Plateau(); wrong.monitor = "val_loss"
        with self.assertRaisesRegex(ValueError, "Original LR"):
            wrapper.configure_callbacks([wrong], self.directory, "head", 3, Plateau)

    def test_wrapper_routes_sampler_and_restores_original_dependencies_after_failure(self):
        original_sampler = sys.modules["controlled_sampling"]
        factory = lambda *args, **kwargs: [Plateau()]
        training = types.SimpleNamespace(training_callbacks=factory,
            tf=types.SimpleNamespace(keras=types.SimpleNamespace(callbacks=types.SimpleNamespace(ReduceLROnPlateau=Plateau))))
        def main():
            self.assertEqual(sys.modules["controlled_sampling"].__name__, "budget_extension_sampling")
            callbacks = training.training_callbacks(self.directory, "finetune", 12)
            self.assertEqual(callbacks[0].patience, 2)
            raise RuntimeError("expected training failure")
        training.main = main
        with patch.dict(sys.modules, {"train_multitask": training}), self.assertRaisesRegex(RuntimeError, "expected"):
            wrapper.main()
        self.assertIs(sys.modules["controlled_sampling"], original_sampler)
        self.assertIs(training.training_callbacks, factory)

    def history(self, fine_values, head_values=(.2, .3)):
        for stage, values in (("head", head_values), ("finetune", fine_values)):
            pd.DataFrame({"epoch": range(len(values)), "val_operating_score": values}).to_csv(
                self.directory / f"training_{stage}.csv", index=False)
            (self.directory / f"best_{stage}_model.keras").write_bytes(stage.encode())

    def test_checkpoint_selection_requires_full_budget_and_retains_earliest_tie(self):
        self.history([.4] * 4 + [.7] * 8)
        selected = study.select_checkpoint(self.directory, 12)["selected"]
        self.assertEqual((selected["stage"], selected["epoch_one_based"]), ("finetune", 5))
        self.history([.4] * 11)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            study.select_checkpoint(self.directory, 12)
        self.history([.4] * 12, (.4, .4))
        self.assertEqual(study.select_checkpoint(self.directory, 12)["selected"]["stage"], "head")

    def gate_fixture(self, score, stage="finetune", epoch=5):
        pair = self.directory / f"pair_{score}_{stage}_{epoch}"
        for arm, selected in (("control", {"score": .6, "stage": "finetune", "epoch_one_based": 3}),
                ("candidate", {"score": score, "stage": stage, "epoch_one_based": epoch})):
            (pair / arm).mkdir(parents=True)
            save_json(pair / arm / "selection.json", {"selected": selected})
        return pair

    def test_inner_gate_requires_strict_improvement_and_later_fine_checkpoint(self):
        for score, stage, epoch, expected in ((.61, "finetune", 5, True), (.6, "finetune", 12, False),
                (.59, "finetune", 8, False), (.7, "head", 2, False), (.7, "finetune", 4, False)):
            pair = self.gate_fixture(score, stage, epoch)
            gate = study.inner_selection_gate(pair)
            self.assertIs(gate["passed"], expected)
            self.assertFalse(gate["calibration_or_scoring_used"])
            self.assertFalse((pair / "candidate/calibration").exists())
            self.assertEqual(gate, study.inner_selection_gate(pair))

    def trigger_fixture(self, success):
        first = self.directory / "first"
        (first / "seed_42").mkdir(parents=True)
        save_json(first / "experiment_plan.json", {"frozen": True})
        save_json(first / "seed_42/report.json", {"pilot_success": success})
        save_json(first / "seed_42/pair_complete.json", {"outputs_sha256": {
            "report.json": file_hash(first / "seed_42/report.json")}})
        save_json(first / "study_complete.json", {"outputs_sha256": {
            "seed_42/pair_complete.json": file_hash(first / "seed_42/pair_complete.json")}})
        save_json(first / "final_verification.json", {"status": "passed", "issues": [], "checked_sha256": {
            study.relative(path): file_hash(path) for path in (first / "study_complete.json", first / "seed_42/report.json")}})
        program = self.directory / "program.json"
        program.write_text("fixed prospective program")
        plan = {"program_intent": {"sha256": file_hash(program),
            "first_plan_sha256": file_hash(first / "experiment_plan.json")}}
        return first, program, plan

    def test_only_completed_first_pilot_failure_activates_fallback(self):
        first, program, plan = self.trigger_fixture(False)
        with patch.object(study, "FIRST", first), patch.object(study, "PROGRAM", program):
            result = study.activate_fallback(self.directory, plan)
            self.assertFalse(result["first_pilot_success"])
            self.assertEqual(result, study.activate_fallback(self.directory, plan))
            (first / "seed_42/report.json").write_text("tampered")
            with self.assertRaises(ValueError):
                study.activate_fallback(self.directory, plan)

    def test_passing_first_pilot_prohibits_fallback_even_if_repeats_fail(self):
        first, program, plan = self.trigger_fixture(True)
        save_json(first / "study_result.json", {"decision": {"accepted": False}, "completed_seeds": [42, 137, 314]})
        with patch.object(study, "FIRST", first), patch.object(study, "PROGRAM", program):
            with self.assertRaisesRegex(ValueError, "prohibited"):
                study.activate_fallback(self.directory, plan)

    def test_activation_requires_successful_verifier_bound_to_current_pilot_result(self):
        first, program, plan = self.trigger_fixture(False)
        path = first / "final_verification.json"
        original = study.read_json(path)
        with patch.object(study, "FIRST", first), patch.object(study, "PROGRAM", program):
            for changes in ({"status": "failed"}, {"issues": ["mismatch"]}, {"checked_sha256": {}}):
                save_json(path, {**original, **changes})
                with self.assertRaises(ValueError):
                    study.activate_fallback(self.directory, plan)

    def test_inner_rejected_pair_finishes_training_without_outer_inference(self):
        pair = self.directory / "seed_137"
        runs = []
        for arm, score, epoch in (("control", .65, 3), ("candidate", .64, 9)):
            run = pair / arm / "training/run_1"
            run.mkdir(parents=True)
            runs.append(run)
            save_json(run / "model_initialization.json", {"sha256": "same initialization"})
            save_json(run / "metadata_schema.json", {"age_median": 55})
            save_json(pair / arm / "training_complete.json", {"outputs_sha256": {}})
            save_json(pair / arm / "selection.json", {"selected": {
                "score": score, "stage": "finetune", "epoch_one_based": epoch}})
        with (patch.object(study, "check_frozen"), patch.object(study, "train_arm", side_effect=runs) as training,
                patch.object(study, "combine_scores") as combine):
            report = study.run_pair(self.directory, {"fixed": True}, 137)
        self.assertEqual(training.call_count, 2)
        combine.assert_not_called()
        self.assertFalse(report["pilot_success"])
        self.assertTrue(report["outer_evaluation_skipped"])
        self.assertNotIn("thresholds", report)
        self.assertNotIn("metrics", report)
        self.assertTrue((pair / "pair_complete.json").exists())
        self.assertFalse((pair / "candidate/calibration").exists())

    def test_late_preregistration_is_rejected_before_reference_access(self):
        first = self.directory / "first"
        (first / "seed_42").mkdir(parents=True)
        (first / "seed_42/report.json").write_text("outcomes exist")
        with patch.object(study, "FIRST", first), self.assertRaisesRegex(ValueError, "before current"):
            study.prepare(self.directory / "late")


if __name__ == "__main__":
    unittest.main()
