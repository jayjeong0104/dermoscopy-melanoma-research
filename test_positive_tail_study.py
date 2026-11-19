"""Positive-group isolation, strict selection gates, and cached evidence guards."""
import copy
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import positive_tail_study as study
import train_positive_tail as wrapper
from controlled_sampling import canonical_frame, derive_base_source_weights, make_policy
from positive_tail_sampling import make_policy as make_tail_policy
from compare_model_runs import file_hash
from foundation_common import save_json


def fitting_frame():
    rows = []
    for source in ("A", "B"):
        for target in (0, 1):
            for patient in range(10):
                for lesion in range(2 if patient == 0 else 1):
                    for photo in range(3 if lesion == 0 and patient == 0 else 1):
                        identity = f"{source}_{target}_{patient}_{lesion}_{photo}"
                        rows.append({"source": source, "image_id": identity,
                            "lesion_id": f"{source}_{target}_{patient}_{lesion}", "patient_id": f"p{patient}",
                            "split_group_id": f"{source}::p{patient}", "target": target,
                            "diagnosis": "MEL" if target else "NV", "diagnosis_label_available": 1,
                            "sha256": identity, "image_path": identity + ".jpg", "width": 600, "height": 450,
                            "study_role": "fit", "original_fold": 2, "age_approx": 55})
    return pd.DataFrame(rows)


class PositiveTailStudyTests(unittest.TestCase):
    def setUp(self):
        scratch = study.ROOT / "artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def policies(self):
        frame = fitting_frame()
        source_weights = derive_base_source_weights(frame)
        weights = frame.loc[frame.target.eq(1), ["source", "split_group_id"]].drop_duplicates().copy()
        weights["group_weight"] = np.where(weights.split_group_id.str.endswith(("p0", "p1")), 2, 1)
        control = make_policy(frame, source_weights, seed=42, metadata_age_median=55.)
        candidate = make_tail_policy(frame, source_weights, seed=42, metadata_age_median=55., positive_group_weights=weights)
        return frame, control, candidate

    def test_positive_weighting_preserves_all_negative_draws_and_conditional_exposure(self):
        frame, control, candidate = self.policies()
        proof = study.verify_positive_schedule(frame, control, candidate)
        self.assertTrue(proof["expected_negative_probabilities_identical"])
        self.assertTrue(proof["conditional_positive_lesion_photo_probabilities_unchanged"])
        self.assertLessEqual(proof["maximum_expected_positive_group_exposure_ratio"], 2.)
        for stage in proof["stages"].values():
            self.assertTrue(stage["negative_draws_and_positions_identical"])
            self.assertTrue(stage["source_class_positions_identical"])
            self.assertGreater(stage["changed_positive_positions"], 0)

    def test_unit_weights_reproduce_the_complete_original_schedule(self):
        frame, control, candidate = self.policies()
        weights = pd.DataFrame(candidate["positive_group_weights"])
        weights["group_weight"] = 1
        null = make_tail_policy(frame, derive_base_source_weights(frame), seed=42,
            metadata_age_median=55., positive_group_weights=weights)
        self.assertTrue(study.verify_null_schedule(control, null))
        null["stages"]["head"]["draw_indices"][0] += 1
        with self.assertRaisesRegex(ValueError, "complete draw schedule"):
            study.verify_null_schedule(control, null)

    def test_negative_draw_change_is_rejected_even_with_unchanged_source_and_class(self):
        frame, control, candidate = self.policies()
        canonical = canonical_frame(frame)
        draws = candidate["stages"]["head"]["draw_indices"]
        position = next(i for i, row in enumerate(draws) if canonical.iloc[row].target == 0)
        original = canonical.iloc[draws[position]]
        replacement = canonical.index[canonical.target.eq(0) & canonical.source.eq(original.source)
            & canonical.image_id.ne(original.image_id)][0]
        draws[position] = int(replacement)
        with self.assertRaisesRegex(ValueError, "negative draw"):
            study.verify_positive_schedule(frame, control, candidate)

    def test_positive_probability_change_cannot_silently_reweight_photos(self):
        frame, control, candidate = self.policies()
        canonical = canonical_frame(frame)
        row = canonical.index[canonical.target.eq(1)][0]
        candidate["images"][row]["expected_probability"] *= 1.1
        with self.assertRaisesRegex(ValueError, "conditional lesion/photo"):
            study.verify_positive_schedule(frame, control, candidate)

    def test_source_or_budget_changes_are_not_part_of_the_intervention(self):
        frame, control, candidate = self.policies()
        for mutate in (lambda p: p.update(metadata_age_median=56.),
                       lambda p: p["stages"]["finetune"].update(epochs=12)):
            bad = copy.deepcopy(candidate); mutate(bad)
            with self.assertRaises(ValueError):
                study.verify_positive_schedule(frame, control, bad)

    def test_training_arguments_are_identical_except_output_and_policy_paths(self):
        values = [study.argument_map(study.training_arguments(self.directory, arm, 42)) for arm in ("control", "candidate")]
        for key in ("--output-root", "--sampling-policy-file"):
            self.assertNotEqual(values[0].pop(key), values[1].pop(key))
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[0]["--fine-tune-epochs"], "4")
        self.assertEqual(values[0]["--risk-loss"], "bce")
        self.assertEqual(values[0]["--diagnosis-loss-weight"], "0.25")
        self.assertEqual(values[0]["--weights"], "imagenet")
        self.assertNotIn("--warm-start-model", values[0])

    def test_wrapper_only_routes_sampler_and_restores_it_after_failure(self):
        original_sampler = sys.modules["controlled_sampling"]
        def main():
            self.assertEqual(sys.modules["controlled_sampling"].__name__, "positive_tail_sampling")
            raise RuntimeError("expected trainer failure")
        training = types.SimpleNamespace(main=main)
        with patch.dict(sys.modules, {"train_multitask": training}), self.assertRaisesRegex(RuntimeError, "expected"):
            wrapper.main()
        self.assertIs(sys.modules["controlled_sampling"], original_sampler)
        self.assertEqual(set(vars(training)), {"main"})

    def history(self, fine_values, head_values=(.2, .3)):
        for stage, values in (("head", head_values), ("finetune", fine_values)):
            pd.DataFrame({"epoch": range(len(values)), "val_operating_score": values}).to_csv(
                self.directory / f"training_{stage}.csv", index=False)
            (self.directory / f"best_{stage}_model.keras").write_bytes(stage.encode())

    def test_checkpoint_selection_requires_complete_budget_and_earliest_ties(self):
        self.history([.4, .7, .7, .5])
        self.assertEqual(study.select_checkpoint(self.directory, 4)["selected"]["epoch_one_based"], 2)
        self.history([.4] * 3)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            study.select_checkpoint(self.directory, 4)
        self.history([.4] * 4, (.4, .4))
        self.assertEqual(study.select_checkpoint(self.directory, 4)["selected"]["stage"], "head")

    def gate_fixture(self, score, stage="finetune", epoch=2):
        pair = self.directory / f"pair_{score}_{stage}_{epoch}"
        for arm, selected in (("control", {"score": .6, "stage": "finetune", "epoch_one_based": 3}),
                ("candidate", {"score": score, "stage": stage, "epoch_one_based": epoch})):
            (pair / arm).mkdir(parents=True)
            save_json(pair / arm / "selection.json", {"selected": selected})
        return pair

    def test_inner_gate_requires_strict_gain_but_no_late_epoch_condition(self):
        for score, stage, epoch, expected in ((.61, "finetune", 1, True), (.61, "head", 2, True),
                (.6, "finetune", 4, False), (.59, "finetune", 4, False)):
            pair = self.gate_fixture(score, stage, epoch)
            gate = study.inner_selection_gate(pair)
            self.assertIs(gate["passed"], expected)
            self.assertFalse(gate["calibration_or_scoring_used"])
            self.assertEqual(gate, study.inner_selection_gate(pair))

    def test_inner_rejection_finishes_both_trainings_and_never_calls_outer_inference(self):
        pair = self.directory / "seed_137"
        runs = []
        for arm, score in (("control", .65), ("candidate", .64)):
            run = pair / arm / "training/run_1"
            run.mkdir(parents=True); runs.append(run)
            save_json(run / "model_initialization.json", {"sha256": "same initialization"})
            save_json(run / "metadata_schema.json", {"age_median": 55})
            save_json(pair / arm / "training_complete.json", {"outputs_sha256": {}})
            save_json(pair / arm / "selection.json", {"selected": {"score": score, "stage": "finetune", "epoch_one_based": 3}})
        with (patch.object(study, "check_frozen"), patch.object(study, "train_arm", side_effect=runs) as training,
                patch.object(study, "combine_scores") as combine):
            report = study.run_pair(self.directory, {"fixed": True}, 137)
        self.assertEqual(training.call_count, 2)
        combine.assert_not_called()
        self.assertTrue(report["outer_evaluation_skipped"])
        self.assertFalse(report["pilot_success"])
        self.assertNotIn("thresholds", report)
        self.assertNotIn("metrics", report)
        self.assertTrue((pair / "pair_complete.json").exists())
        self.assertFalse((pair / "candidate/calibration").exists())

    def test_changed_actual_training_recipe_cannot_reuse_the_cached_control(self):
        before = study.training_arguments(self.directory, "control", 42)
        after = before.copy(); after[after.index("--risk-loss") + 1] = "focal"
        with self.assertRaisesRegex(ValueError, "recipe"):
            study.match_training_arguments(before, after, {})

    def evidence_fixture(self):
        origin = self.directory / "origin"
        names = ["data/base_training_manifest.csv", "audit/audit_complete.json", "audit/oof_predictions.csv",
            "audit/audited_lesions.csv", "audit/audit_report.json", "audit/audit_plan.json", "audit/fit_manifest.csv",
            "audit/oof_evidence.json"]
        names += [f"audit/fold_{fold}/{name}" for fold in (0, 1) for name in (
            "train_manifest.csv", "selection_manifest.csv", "oof_manifest.csv", "training_complete.json", "oof/inference_complete.json")]
        for name in names:
            path = origin / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        completions = [f"audit/fold_{fold}/{name}" for fold in (0, 1) for name in (
            "training_complete.json", "oof/inference_complete.json")]
        save_json(origin / "audit/oof_evidence.json", {"folds": [{"fold": fold,
            "training_complete_path": f"fold_{fold}/training_complete.json",
            "training_complete_sha256": file_hash(origin / f"audit/fold_{fold}/training_complete.json"),
            "oof_inference_complete_sha256": file_hash(origin / f"audit/fold_{fold}/oof/inference_complete.json")}
            for fold in (0, 1)]})
        verification = origin / "final_verification.json"
        save_json(verification, {"status": "passed", "issues": [],
            "checked_sha256": {study.relative(origin / name): file_hash(origin / name) for name in names if name not in completions}})
        names.append("final_verification.json")
        inputs = {str(origin / name): file_hash(origin / name) for name in names}
        marker = {"inputs_sha256": inputs, "model_outputs_read": True,
            "historical_fitting_oof_predictions_read": True,
            "selection_calibration_or_scoring_predictions_read": False,
            "input_images_read": False, "training_launched": False}
        return origin, {"inputs_sha256": inputs}, marker

    def test_all_oof_evidence_is_verified_and_other_prediction_cohorts_are_rejected(self):
        origin, audit, marker = self.evidence_fixture()
        with patch.object(study, "ORIGIN", origin):
            self.assertEqual(len(study.verify_training_audit_evidence(audit, marker)), 19)
            with self.assertRaisesRegex(ValueError, "fitting-OOF"):
                study.verify_training_audit_evidence(audit, {**marker,
                    "selection_calibration_or_scoring_predictions_read": True})
            bad = copy.deepcopy(audit)
            bad["inputs_sha256"][str(origin / "data/scored_predictions.csv")] = "not allowed"
            with self.assertRaisesRegex(ValueError, "scope"):
                study.verify_training_audit_evidence(bad, {**marker, "inputs_sha256": bad["inputs_sha256"]})

    def test_rehashed_oof_mutations_still_fail_original_independent_binding(self):
        origin, audit, marker = self.evidence_fixture()
        path = origin / "audit/oof_predictions.csv"
        path.write_text("modified OOF predictions")
        audit["inputs_sha256"][str(path)] = file_hash(path)
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "independent verification"):
            study.verify_training_audit_evidence(audit, marker)

    def test_original_verifier_must_have_no_integrity_issues(self):
        origin, audit, marker = self.evidence_fixture()
        path = origin / "final_verification.json"
        record = study.read_json(path)
        save_json(path, {**record, "issues": ["group overlap"]})
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "passed independent"):
            study.verify_training_audit_evidence(audit, marker)

    def test_transitive_completion_evidence_cannot_be_rehashed_independently(self):
        origin, audit, marker = self.evidence_fixture()
        path = origin / "audit/fold_0/training_complete.json"
        path.write_text("changed fold completion")
        audit["inputs_sha256"][str(path)] = file_hash(path)
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "independent verification"):
            study.verify_training_audit_evidence(audit, marker)

    def software_fixture(self):
        output = self.directory / "study"
        attempts = output / "software_attempts"
        attempts.mkdir(parents=True)
        sources = ("positive_tail_study.py", "train_positive_tail.py", "positive_tail_sampling.py",
            "positive_tail_audit.py", "verify_positive_tail_study.py", "check_positive_tail_software.py")
        for name in (*sources, "write_positive_tail_report.py"):
            (self.directory / name).write_text(name)
        log = attempts / "attempt_1.log"
        log.write_text("Ran 20 tests\nOK\n")
        evidence = {"attempt": 1, "checks": [{"passed": True, "tests": 20, "log": "software_attempts/attempt_1.log"}],
            "logs_sha256": {"software_attempts/attempt_1.log": file_hash(log)},
            "pretraining_source_sha256": {name: file_hash(self.directory / name) for name in sources},
            "reporting_source_sha256": {"write_positive_tail_report.py": file_hash(self.directory / "write_positive_tail_report.py")}}
        record = attempts / "attempt_1.json"
        save_json(record, evidence)
        evidence["attempt_records_sha256"] = {"software_attempts/attempt_1.json": file_hash(record)}
        save_json(output / "software_verification.json", evidence)
        return output, evidence

    def test_freezing_requires_successful_current_software_and_preserved_logs(self):
        output, evidence = self.software_fixture()
        with patch.object(study, "ROOT", self.directory):
            bindings = study.verify_software_evidence(output)
            self.assertEqual(len(bindings), 3)
            (output / "software_attempts/attempt_1.log").write_text("tampered log")
            with self.assertRaisesRegex(ValueError, "changed"):
                study.verify_software_evidence(output)

    def test_failed_checks_or_source_changes_block_plan_freezing(self):
        output, evidence = self.software_fixture()
        with patch.object(study, "ROOT", self.directory):
            bad = copy.deepcopy(evidence); bad["checks"][0]["passed"] = False
            save_json(output / "software_verification.json", bad)
            with self.assertRaisesRegex(ValueError, "Passed software"):
                study.verify_software_evidence(output)
            save_json(output / "software_verification.json", evidence)
            (self.directory / "positive_tail_study.py").write_text("changed implementation")
            with self.assertRaisesRegex(ValueError, "source changed"):
                study.verify_software_evidence(output)


if __name__ == "__main__":
    unittest.main()
