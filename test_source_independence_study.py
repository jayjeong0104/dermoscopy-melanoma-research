"""Source/class-independence isolation and immutable external-reference guards."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from compare_model_runs import file_hash
from controlled_sampling import canonical_frame, derive_base_source_weights, expected_probabilities, make_policy
from foundation_common import save_json
import source_independence_study as study


def fitting_frame():
    rows = []
    for source, target, patient, lesion, photos in (("A", 0, "a0", "an1", 1), ("A", 0, "a0", "an2", 3),
            ("A", 1, "a1", "ap1", 1), ("A", 1, "a1", "ap2", 3),
            ("B", 0, "b0", "bn1", 2), ("B", 0, "b2", "bn2", 1),
            ("B", 1, "b1", "bp1", 2)):
        for photo in range(photos):
            image = f"{lesion}_{photo}"
            rows.append({"source": source, "image_id": image, "lesion_id": lesion, "patient_id": patient,
                "split_group_id": f"{source}::{patient}", "target": target,
                "diagnosis": "MEL" if target else "NV", "diagnosis_label_available": 1,
                "sha256": f"hash_{image}", "image_path": f"{image}.jpg", "width": 600, "height": 450,
                "study_role": "fit", "original_fold": 2, "age_approx": 55})
    return pd.DataFrame(rows)


class SourceIndependenceStudyTests(unittest.TestCase):
    def setUp(self):
        scratch = study.ROOT / "artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_original_marginal_source_mass_defines_both_candidate_classes(self):
        frame = fitting_frame()
        actual = study.derive_class_independent_source_weights(frame)
        self.assertEqual(actual, {"0": {"A": .375, "B": .625}, "1": {"A": .375, "B": .625}})
        self.assertEqual(derive_base_source_weights(frame), {"0": {"A": 1/3, "B": 2/3}, "1": {"A": .5, "B": .5}})
        extra = frame.iloc[[0]].copy()
        extra["image_id"], extra["sha256"], extra["image_path"] = "extra", "extra_sha", "extra.jpg"
        self.assertEqual(study.derive_class_independent_source_weights(pd.concat([frame, extra], ignore_index=True)), actual)

    def test_conditional_sampling_and_class_mass_remain_fixed_but_source_quotas_change(self):
        frame = fitting_frame()
        canonical = canonical_frame(frame)
        before = derive_base_source_weights(frame)
        after = study.derive_class_independent_source_weights(frame)
        probabilities = [expected_probabilities(canonical, weights) for weights in (before, after)]
        for p in probabilities:
            self.assertAlmostEqual(p[canonical.target.eq(1)].sum(), .25)
            self.assertAlmostEqual(p[canonical.target.eq(0)].sum(), .75)
        for _, indices in canonical.groupby(["source", "target"]).indices.items():
            np.testing.assert_allclose(probabilities[0][indices] / probabilities[0][indices].sum(),
                probabilities[1][indices] / probabilities[1][indices].sum(), rtol=0, atol=1e-15)
        for _, group in canonical.groupby("source"):
            indices = group.index
            self.assertAlmostEqual(probabilities[0][indices].sum(), probabilities[1][indices].sum())
            positive = group.loc[group.target.eq(1)].index
            self.assertAlmostEqual(probabilities[1][positive].sum() / probabilities[1][indices].sum(), .25)
        policies = [make_policy(frame, weights, seed=42, steps_per_epoch=16, metadata_age_median=55.) for weights in (before, after)]
        for stage in ("head", "finetune"):
            draws = [canonical.iloc[policy["stages"][stage]["draw_indices"]] for policy in policies]
            self.assertEqual(int(draws[0].target.sum()), int(draws[1].target.sum()))
            self.assertNotEqual(int((draws[0].target.eq(1) & draws[0].source.eq("A")).sum()),
                int((draws[1].target.eq(1) & draws[1].source.eq("A")).sum()))
        self.assertTrue(all(policy["version"] == 1 for policy in policies))
        rounding = study.verify_realized_source_rounding(frame, *policies)
        self.assertTrue(all(abs(row["difference"]) <= 1 for row in rounding))

    def test_realized_source_rounding_cannot_hide_changed_source_or_class_totals(self):
        frame = fitting_frame()
        canonical = canonical_frame(frame)
        policy = make_policy(frame, derive_base_source_weights(frame), seed=42,
            steps_per_epoch=16, metadata_age_median=55.)
        bad = copy.deepcopy(policy)
        draws = bad["stages"]["head"]["draw_indices"]
        source_b_negative = canonical.index[canonical.source.eq("B") & canonical.target.eq(0)][0]
        positions = [i for i, row in enumerate(draws)
            if canonical.iloc[row].source == "A" and canonical.iloc[row].target == 0]
        for position in positions[:2]:
            draws[position] = int(source_b_negative)
        with self.assertRaisesRegex(ValueError, "one-draw"):
            study.verify_realized_source_rounding(frame, policy, bad)
        bad = copy.deepcopy(policy)
        bad["stages"]["head"]["draw_indices"] = bad["stages"]["head"]["draw_indices"][:-1]
        with self.assertRaisesRegex(ValueError, "stage budget"):
            study.verify_realized_source_rounding(frame, policy, bad)

    def test_source_mass_rejects_selection_or_validation_data(self):
        frame = fitting_frame()
        for column, value in (("study_role", "selection"), ("original_fold", 1), ("original_fold", 0)):
            bad = frame.copy()
            bad.loc[0, column] = value
            with self.assertRaisesRegex(ValueError, "fitting pool"):
                study.derive_class_independent_source_weights(bad)

    def test_independence_requires_both_classes_in_each_source(self):
        frame = fitting_frame()
        frame = frame.loc[~(frame.source.eq("B") & frame.target.eq(1))]
        with self.assertRaisesRegex(ValueError, "every source"):
            study.derive_class_independent_source_weights(frame)

    def test_external_preflight_disclosed_and_every_bound_file_rechecked(self):
        origin = self.directory / "origin"
        origin.mkdir()
        completion = origin / "study_complete.json"
        completion.write_text("immutable original completion")
        evidence = origin / "evidence.json"
        evidence.write_text("immutable evidence")
        preflight = self.directory / "original_preflight.json"
        save_json(preflight, {"status": "passed", "issues": [], "original_study": study.relative(origin),
            "original_study_complete_sha256": file_hash(completion),
            "checked_sha256": {study.relative(evidence): file_hash(evidence)}})
        with patch.object(study, "ORIGIN", origin), patch.object(study, "PREFLIGHT", preflight):
            study.verify_preflight_reference(self.directory)
            record = study.read_json(self.directory / "preflight_reference.json")
            self.assertFalse(record["new_full_verifier_run"])
            self.assertTrue(record["all_bound_hashes_rechecked"])
            self.assertEqual(record["origin_sha256"], file_hash(preflight))
            evidence.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Preflight artifact changed"):
                study.verify_preflight_reference(self.directory)

    def test_external_preflight_cannot_omit_binding_or_substitute_completion(self):
        origin = self.directory / "origin"
        origin.mkdir()
        completion = origin / "study_complete.json"
        completion.write_text("immutable completion")
        preflight = self.directory / "original_preflight.json"
        record = {"status": "passed", "issues": [], "original_study": study.relative(origin),
            "original_study_complete_sha256": file_hash(completion), "checked_sha256": {}}
        with patch.object(study, "ORIGIN", origin), patch.object(study, "PREFLIGHT", preflight):
            save_json(preflight, record)
            with self.assertRaisesRegex(ValueError, "lacks checked"):
                study.verify_preflight_reference(self.directory)
            save_json(preflight, {**record, "original_study_complete_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "completion changed"):
                study.verify_preflight_reference(self.directory)

    def audit_evidence_fixture(self):
        origin = self.directory / "origin"
        (origin / "audit").mkdir(parents=True)
        (origin / "data").mkdir()
        manifest = origin / "data/base_training_manifest.csv"
        manifest.write_text("fitting and selection manifest")
        records = {}
        for name in ("oof_predictions.csv", "audited_lesions.csv", "audit_report.json"):
            path = origin / "audit" / name
            path.write_text(name)
            records[name] = file_hash(path)
        completion = origin / "audit/audit_complete.json"
        save_json(completion, {"input_sha256": {"oof_predictions.csv": records["oof_predictions.csv"]},
            "outputs_sha256": {name: value for name, value in records.items() if name != "oof_predictions.csv"}})
        inputs = {str(path): file_hash(path) for path in [manifest, completion,
            *[origin / "audit" / name for name in records]]}
        marker = {"inputs_sha256": inputs, "model_outputs_read": True,
            "historical_fitting_oof_predictions_read": True,
            "selection_calibration_or_scoring_predictions_read": False,
            "input_images_read": False, "training_launched": False}
        return origin, {"inputs_sha256": inputs}, marker

    def test_audit_evidence_rejects_other_prediction_cohorts_and_content_changes(self):
        origin, audit, marker = self.audit_evidence_fixture()
        with patch.object(study, "ORIGIN", origin):
            self.assertEqual(len(study.verify_training_audit_evidence(audit, marker)), 5)
            with self.assertRaisesRegex(ValueError, "fitting-OOF"):
                study.verify_training_audit_evidence(audit, {**marker,
                    "selection_calibration_or_scoring_predictions_read": True})
            wrong = copy.deepcopy(audit)
            wrong["inputs_sha256"][str(origin / "data/scored_predictions.csv")] = "fake"
            with self.assertRaisesRegex(ValueError, "scope"):
                study.verify_training_audit_evidence(wrong, {**marker, "inputs_sha256": wrong["inputs_sha256"]})
            (origin / "audit/oof_predictions.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                study.verify_training_audit_evidence(audit, marker)

    def test_audit_cannot_rehash_modified_oof_evidence_without_original_binding(self):
        origin, audit, marker = self.audit_evidence_fixture()
        path = origin / "audit/oof_predictions.csv"
        path.write_text("changed")
        audit["inputs_sha256"][str(path)] = file_hash(path)
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "original completion"):
            study.verify_training_audit_evidence(audit, marker)

    def recipe(self):
        old, new = self.directory / "old", self.directory / "new"
        old.mkdir(); new.mkdir()
        before, after = [], []
        config = {"warm_start_model": None, "hard_negative_weights": None, "mixed_precision_policy": "mixed_float16"}
        for flag, name in (("--manifest", "manifest.csv"), ("--fold-assignments", "folds.csv"),
                           ("--sampling-policy-file", "policy.json"), ("--output-root", "training")):
            for directory in (old, new):
                if flag != "--output-root":
                    (directory / name).write_text(name)
            before += [flag, str(old / name)]
            after += [flag, str(new / name)]
            config[flag[2:].replace("-", "_")] = str(old / name)
        shared = ["--weights", "imagenet", "--seed", "42", "--head-epochs", "2", "--require-gpu", "--finalization-mode", "none"]
        before += shared; after += shared
        config.update(weights="imagenet", seed=42, head_epochs=2, require_gpu=True, finalization_mode="none")
        return before, after, config

    def test_reuse_recipe_ignores_only_paths_and_requires_artifact_content_equality(self):
        before, after, config = self.recipe()
        study.match_training_arguments(before, after, config)
        bad = after.copy(); bad[bad.index("--head-epochs")+1] = "4"
        with self.assertRaisesRegex(ValueError, "recipe"):
            study.match_training_arguments(before, bad, config)
        (self.directory / "new/policy.json").write_text("changed draws")
        with self.assertRaisesRegex(ValueError, "artifact contents"):
            study.match_training_arguments(before, after, config)

    def test_actual_configuration_and_initialization_must_match_the_bound_arguments(self):
        before, after, config = self.recipe()
        for changes in ({"seed": 137}, {"require_gpu": False}, {"warm_start_model": "historical.keras"},
                        {"mixed_precision_policy": "float32"}, {"hard_negative_weights": "extra.csv"}):
            with self.assertRaises(ValueError):
                study.match_training_arguments(before, after, {**config, **changes})

    def test_changed_runtime_blocks_reuse_before_model_or_prediction_access(self):
        origin = self.directory / "origin"
        origin.mkdir()
        save_json(origin / "experiment_plan.json", {"runtime": {"python": "old", "packages": {}}})
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "runtime"):
            study.make_external_record(self.directory, fitting_frame(), {"python": "changed", "packages": {}})

    def external_fixture(self):
        origin = self.directory / "origin"
        control = origin / "seed_42/control"
        run = control / "training/run_1"
        run.mkdir(parents=True)
        model = run / "best_finetune_model.keras"
        model.write_bytes(b"bound model")
        selected = {"stage": "finetune", "epoch_one_based": 3, "score": .65,
            "checkpoint": str(model), "sha256": file_hash(model)}
        save_json(control / "selection.json", {"selected": selected})
        save_json(control / "training_complete.json", {"run_dir": str(run), "outputs_sha256": {
            "selection.json": file_hash(control / "selection.json"), "training/run_1/best_finetune_model.keras": file_hash(model)}})
        markers = [control / "training_complete.json"]
        predictions = {}
        for role in ("calibration", "scoring"):
            directory = control / role
            directory.mkdir()
            path = directory / "predictions.csv"
            path.write_text("source,lesion_id,target,direct_probability\nA,x,1,0.8\n")
            save_json(directory / "inference_complete.json", {"outputs_sha256": {"predictions.csv": file_hash(path)}})
            markers.append(directory / "inference_complete.json")
            predictions[role] = {"path": study.relative(path), "sha256": file_hash(path)}
        bindings = {}
        for marker in markers:
            bindings.update(study.completion_bindings(marker.parent, marker.name))
        record = {"reuse_kind": "external_completed_control", "seed": 42, "new_training": False, "new_inference": False,
            "origin_control_directory": study.relative(control), "run_dir": study.relative(run),
            "selected": {**selected, "checkpoint": study.relative(model)},
            "completion_markers": [study.relative(path) for path in markers], "files_sha256": bindings,
            "predictions": predictions}
        return origin, record, run

    def test_external_cache_is_verified_in_original_location_and_tampering_fails(self):
        origin, record, run = self.external_fixture()
        with patch.object(study, "ORIGIN", origin):
            self.assertEqual(study.verify_external_record(record), run.resolve())
            path = study.project_path(record["predictions"]["scoring"]["path"])
            path.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                study.verify_external_record(record)

    def test_external_reference_cannot_omit_phases_or_substitute_run_selection(self):
        origin, record, _ = self.external_fixture()
        with patch.object(study, "ORIGIN", origin):
            for change in ({"completion_markers": []}, {"predictions": {"calibration": record["predictions"]["calibration"]}},
                           {"new_inference": True}, {"seed": 137},
                           {"selected": {**record["selected"], "score": .9}}):
                with self.assertRaises(ValueError):
                    study.verify_external_record({**record, **change})

    def test_external_reference_requires_every_bound_leaf_and_rejects_path_escape(self):
        origin, record, _ = self.external_fixture()
        missing = copy.deepcopy(record)
        missing["files_sha256"].pop(missing["predictions"]["calibration"]["path"])
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "omits"):
            study.verify_external_record(missing)
        outside = self.directory / "outside.txt"
        outside.write_text("bound but outside original study")
        escaped = copy.deepcopy(record)
        escaped["files_sha256"][study.relative(outside)] = file_hash(outside)
        with patch.object(study, "ORIGIN", origin), self.assertRaisesRegex(ValueError, "escapes"):
            study.verify_external_record(escaped)

    def test_fresh_threshold_policy_preserves_cached_control_threshold_and_discloses_chronology(self):
        manifest = self.directory / "calibration_manifest.csv"
        manifest.write_text("bound calibration labels")
        record = {"historical_frozen_policy": {"control_threshold": .2}}
        values = {"control": .2, "candidate": .3, "natural_reference": .1}
        with patch.object(study, "now", return_value="2026-11-06T15:00:00+00:00"):
            first = study.freeze_policy(self.directory, manifest, values, record)
        with patch.object(study, "now", return_value="2026-11-06T16:00:00+00:00"):
            second = study.freeze_policy(self.directory, manifest, values, record)
        self.assertEqual(first, second)
        self.assertTrue(first["reused_control_scoring_predates_this_policy"])
        self.assertFalse(first["scored_labels_used"])
        self.assertEqual(first["target"], .975)
        with self.assertRaisesRegex(ValueError, "historical"):
            study.freeze_policy(self.directory, manifest, {**values, "control": .21}, record)
        with self.assertRaisesRegex(ValueError, "Frozen"):
            study.freeze_policy(self.directory, manifest, {**values, "candidate": .31}, record)

    def test_only_source_policy_and_output_paths_differ_between_training_arms(self):
        before, after = [study.argument_map(study.training_arguments(self.directory, arm, 42))
            for arm in ("control", "candidate")]
        for name in ("--output-root", "--sampling-policy-file"):
            self.assertNotEqual(before.pop(name), after.pop(name))
        self.assertEqual(before, after)
        self.assertEqual(before["--weights"], "imagenet")
        self.assertNotIn("--warm-start-model", before)
        self.assertEqual(before["--finalization-mode"], "none")

    def test_ambiguous_arguments_and_unbounded_completion_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            study.argument_map(["--seed", "42", "--seed", "137"])
        save_json(self.directory / "bad_complete.json", {"outputs_sha256": {"../outside": "fake"}})
        with self.assertRaisesRegex(ValueError, "escaped"):
            study.completion_bindings(self.directory, "bad_complete.json")


if __name__ == "__main__":
    unittest.main()
