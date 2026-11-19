"""Tests guard training-only scope, OOF integrity, and frozen intervention gates."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from audit_training_errors_20261104 import (RULES, aggregate_descriptors, fit_only,
    geometry_associations, hard_negative_gate, negative_weights, pixel_descriptors,
    validate_predictions, verify_oof_evidence)
from compare_model_runs import file_hash
from development_evaluation import fit_recall_threshold


def images():
    rows = []
    for source in ["A", "B", "C"]:
        for fold in [0, 1]:
            for i in range(120):
                positive = i < 20
                name = f"{source}:{fold}:{i}"
                rows.append({"source": source, "image_id": name, "lesion_id": name,
                    "split_group_id": name, "target": int(positive), "diagnosis": "MEL" if positive else "NV",
                    "diagnosis_label_available": 1, "melanoma_label": int(positive),
                    "sha256": "a"*64, "image_path": name+".jpg", "width": 600, "height": 450,
                    "original_fold": 2, "study_role": "fit", "fold": fold})
    return pd.DataFrame(rows)


def scored():
    frame = images()
    predictions = frame[["source", "lesion_id", "split_group_id", "target"]].copy()
    predictions["oof_fold"] = frame.fold
    # Useful ranking in every source/fold, with 40 false alarms per source/fold.
    index = np.tile(np.arange(120), 6)
    predictions["direct_probability"] = np.where(index < 20, .9, np.where(index < 60, .7, .1))
    predictions["audit_threshold"] = .5
    predictions["prediction"] = predictions.direct_probability.ge(.5).astype(int)
    return frame, predictions


class AuditScopeTests(unittest.TestCase):
    def test_only_fitting_images_allowed(self):
        frame = images()
        self.assertEqual(len(fit_only(frame)), len(frame))
        for column, value in [("study_role", "scored"), ("original_fold", 1), ("melanoma_label", 0)]:
            altered = frame.copy()
            altered.loc[0, column] = value
            with self.assertRaises(ValueError):
                fit_only(altered)

    def test_predictions_require_exact_coverage_labels_and_decisions(self):
        frame, predictions = scored()
        result = validate_predictions(frame, predictions)
        self.assertEqual(int(result.false_positive.sum()), 240)
        changes = [predictions.iloc[1:].copy(), predictions.copy(), predictions.copy()]
        changes[1].loc[0, "target"] = 0
        changes[2].loc[0, "prediction"] = 0
        for changed in changes:
            with self.assertRaises(ValueError):
                validate_predictions(frame, changed)

    def test_known_group_must_not_cross_oof_fold(self):
        frame, predictions = scored()
        frame.loc[120, "split_group_id"] = frame.loc[0, "split_group_id"]
        predictions.loc[120, "split_group_id"] = predictions.loc[0, "split_group_id"]
        with self.assertRaises(ValueError):
            validate_predictions(frame, predictions)

    def test_each_fold_has_one_preexisting_threshold(self):
        frame, predictions = scored()
        predictions.loc[1, "audit_threshold"] = .4
        with self.assertRaises(ValueError):
            validate_predictions(frame, predictions)


class AuditDecisionTests(unittest.TestCase):
    def test_useful_ranking_and_lookalike_concentration_pass(self):
        frame, predictions = scored()
        gate = hard_negative_gate(validate_predictions(frame, predictions))
        self.assertTrue(gate["passes"])
        self.assertEqual(gate["useful_ranking_sources"], ["A", "B", "C"])

    def test_all_positive_uninformative_ranking_does_not_justify_mining(self):
        frame, predictions = scored()
        predictions["direct_probability"] = .7
        predictions["prediction"] = 1
        gate = hard_negative_gate(validate_predictions(frame, predictions))
        self.assertFalse(gate["passes"])
        self.assertFalse(gate["criteria"]["useful_within_source_ranking_in_both_folds"])

    def test_one_good_fold_is_not_enough(self):
        frame, predictions = scored()
        predictions.loc[predictions.oof_fold.eq(1), "direct_probability"] = .7
        predictions.loc[predictions.oof_fold.eq(1), "prediction"] = 1
        self.assertFalse(hard_negative_gate(validate_predictions(frame, predictions))["passes"])

    def test_unknown_and_other_cancer_do_not_count_as_benign_lookalikes(self):
        frame, predictions = scored()
        frame.loc[frame.target.eq(0), "diagnosis"] = "BCC"
        self.assertFalse(hard_negative_gate(validate_predictions(frame, predictions))["passes"])
        frame.loc[frame.target.eq(0), "diagnosis"] = "UNKNOWN"
        frame.loc[frame.target.eq(0), "diagnosis_label_available"] = 0
        self.assertFalse(hard_negative_gate(validate_predictions(frame, predictions))["passes"])

    def test_weights_are_capped_and_never_change_positive_or_unknown(self):
        frame, predictions = scored()
        frame.loc[25:34, "diagnosis"] = "UNKNOWN"
        frame.loc[25:34, "diagnosis_label_available"] = 0
        data = validate_predictions(frame, predictions)
        weights = negative_weights(data)
        self.assertEqual(len(weights), len(data))
        self.assertTrue(weights.loc[weights.target.eq(1), "weight"].eq(1).all())
        self.assertTrue(weights.loc[weights.diagnosis.eq("UNKNOWN"), "weight"].eq(1).all())
        for _, group in weights.groupby("source"):
            self.assertLessEqual(int(group.weight.eq(2).sum()), int(group.target.eq(0).sum()*.2))
        self.assertTrue(weights.weight.isin([1, 2]).all())
        # Results must not depend on CSV input ordering.
        again = negative_weights(data.sample(frac=1, random_state=13))
        pd.testing.assert_frame_equal(weights, again)

    def test_hardness_is_ranked_within_fold_source_and_diagnosis(self):
        frame, predictions = scored()
        data = validate_predictions(frame, predictions)
        original = negative_weights(data)
        changed = data.copy()
        where = changed.oof_fold.eq(1) & changed.source.eq("A")
        changed.loc[where, "direct_probability"] = .1 + .2*changed.loc[where, "direct_probability"]
        shifted = negative_weights(changed)
        pd.testing.assert_frame_equal(original[["source", "lesion_id", "weight"]], shifted[["source", "lesion_id", "weight"]])


class DescriptorTests(unittest.TestCase):
    def test_geometry_preserves_image_and_detects_black_frame(self):
        pixels = np.full((100, 200, 3), 255, dtype=np.uint8)
        pixels[:20] = 0
        pixels[-20:] = 0
        image = Image.fromarray(pixels)
        before = np.asarray(image).copy()
        description = pixel_descriptors(image)
        self.assertGreater(description["dark_fraction"], .3)
        self.assertGreater(description["border_dark_fraction"], .5)
        np.testing.assert_array_equal(before, np.asarray(image))

    def test_multiphoto_geometry_aggregates_per_lesion_and_checks_identity(self):
        frame = images().iloc[:2].copy()
        frame.loc[1, "lesion_id"] = frame.loc[0, "lesion_id"]
        values = frame[["source", "image_id", "lesion_id", "sha256", "width", "height"]].copy()
        values["dark_fraction"] = [0., 1.]
        values["border_dark_fraction"] = [0., 1.]
        result = aggregate_descriptors(frame, values)
        self.assertEqual(len(result), 1)
        self.assertEqual(float(result.dark_fraction.iloc[0]), .5)
        with self.assertRaises(ValueError):
            aggregate_descriptors(frame, values.iloc[:1])

    def test_source_confounding_alone_does_not_pass_geometry_screen(self):
        frame, predictions = scored()
        data = validate_predictions(frame, predictions)
        for name in ["high_dark", "high_border_dark", "non_square"]:
            data[name] = data.source.eq("A")
        result = geometry_associations(data)
        self.assertTrue(all(not x["passes_association_screen"] for x in result["repeatability"].values()))
        self.assertFalse(result["automatic_intervention"])


class EvidenceTests(unittest.TestCase):
    def create_evidence(self, root):
        frame, predictions = scored()
        (root / "audit_plan.json").write_text(json.dumps({"rules": RULES}))
        evidence = {"prediction_provider": "fresh_imagenet_b1_group_oof", "project_warm_start": False,
            "audit_plan_sha256": file_hash(root / "audit_plan.json"), "folds": []}
        all_predictions, all_images = [], []
        for fold in [0, 1]:
            folder = root / f"fold_{fold}"
            folder.mkdir()
            complement = frame.loc[frame.fold.ne(fold)]
            selection = complement.loc[complement.index % 5 == 0]
            train = complement.drop(selection.index)
            held = frame.loc[frame.fold.eq(fold)]
            for name, data in [("train", train), ("selection", selection), ("oof", held)]:
                data.to_csv(folder / f"{name}_manifest.csv", index=False)
            for name, data in [("selection", selection), ("oof", held)]:
                destination = folder / name
                destination.mkdir()
                scores = predictions.loc[data.index].drop(columns=["oof_fold", "audit_threshold", "prediction"])
                scores.to_csv(destination / "predictions.csv", index=False)
                image_scores = data[["source", "image_id", "lesion_id", "target"]].copy()
                image_scores["direct_probability"] = scores.direct_probability.to_numpy()
                image_scores.to_csv(destination / "image_predictions.csv", index=False)
                complete = {"outputs_sha256": {x: file_hash(destination / x) for x in ["predictions.csv", "image_predictions.csv"]}}
                (destination / "inference_complete.json").write_text(json.dumps(complete))
            selected = pd.read_csv(folder / "selection/predictions.csv")
            threshold = fit_recall_threshold(selected.target, selected.direct_probability, .95)
            scored_part = pd.read_csv(folder / "oof/predictions.csv").assign(oof_fold=fold, audit_threshold=threshold)
            scored_part["prediction"] = scored_part.direct_probability.ge(threshold).astype(int)
            all_predictions.append(scored_part)
            all_images.append(pd.read_csv(folder / "oof/image_predictions.csv").assign(oof_fold=fold))
            (folder / "model.keras").write_bytes(b"synthetic checkpoint for integrity testing")
            (folder / "training_complete.json").write_text(json.dumps({"outputs_sha256": {"model.keras": file_hash(folder / "model.keras")}}))
            evidence["folds"].append({"fold": fold, "training_manifest": f"fold_{fold}/train_manifest.csv",
                "selection_manifest": f"fold_{fold}/selection_manifest.csv", "scored_manifest": f"fold_{fold}/oof_manifest.csv",
                "initialization": "imagenet", "checkpoint_path": str(folder / "model.keras"),
                "checkpoint_sha256": file_hash(folder / "model.keras"),
                "training_complete_path": str(folder / "training_complete.json"),
                "training_complete_sha256": file_hash(folder / "training_complete.json"),
                "diagnostic_threshold": threshold,
                "selection_predictions_sha256": file_hash(folder / "selection/predictions.csv"),
                "oof_inference_complete_sha256": file_hash(folder / "oof/inference_complete.json")})
        pd.concat(all_images, ignore_index=True).to_csv(root / "oof_image_predictions.csv", index=False)
        return frame, validate_predictions(frame, pd.concat(all_predictions, ignore_index=True)), evidence

    def test_evidence_verifies_fold_sources_and_nested_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame, prediction, evidence = self.create_evidence(root)
            report = verify_oof_evidence(root, frame, prediction, evidence)
            self.assertEqual(len(report["folds"]), 2)
            # Nested completion cannot be bypassed by leaving the outer marker unchanged.
            path = root / "fold_0/oof/image_predictions.csv"
            path.write_text(path.read_text() + "\n")
            with self.assertRaises(ValueError):
                verify_oof_evidence(root, frame, prediction, evidence)

    def test_changed_concatenated_probabilities_or_thresholds_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame, prediction, evidence = self.create_evidence(root)
            changed = prediction.copy()
            changed.loc[0, "direct_probability"] -= .01
            with self.assertRaises(ValueError):
                verify_oof_evidence(root, frame, changed, evidence)
            changed = prediction.copy()
            changed["audit_threshold"] = .1
            with self.assertRaises(ValueError):
                verify_oof_evidence(root, frame, changed, evidence)

    def test_fold_training_cannot_include_scored_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame, prediction, evidence = self.create_evidence(root)
            path = root / "fold_0/train_manifest.csv"
            altered = pd.concat([pd.read_csv(path), frame.iloc[:1]], ignore_index=True)
            altered.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                verify_oof_evidence(root, frame, prediction, evidence)


if __name__ == "__main__":
    unittest.main()
