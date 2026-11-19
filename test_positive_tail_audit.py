"""Validate fixed OOF hardness, fitting provenance and immutable audit outputs."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import positive_tail_audit as audit


def fixture():
    images, predictions = [], []
    for source in ("A", "B"):
        for fold in (0, 1):
            for group in range(5):
                patient = f"{source}_{fold}_patient{group}"
                for target in (0, 1):
                    lesion_count = 2 if target and group == 0 else 1
                    for lesion_number in range(lesion_count):
                        lesion = f"{patient}_target{target}_lesion{lesion_number}"
                        probability = ([.01, .99][lesion_number] if group == 0 else [.01, .15, .4, .7, .8][group]) if target else .3
                        diagnosis = "MEL" if target else "NV"
                        predictions.append({"source": source, "lesion_id": lesion, "split_group_id": patient,
                            "target": target, "diagnosis": diagnosis, "diagnosis_label_available": 1,
                            "study_role": "audit_oof", "oof_fold": fold, "direct_probability": probability,
                            "audit_threshold": .5, "prediction": int(probability >= .5),
                            **{"diagnosis_probability_"+d: probability if d == "MEL" else 1-probability if d == "NV" else 0.
                               for d in sorted(audit.original.DIAGNOSES)}})
                        for photo in range(3 if target and group == 0 and lesion_number == 0 else 1):
                            image = lesion+f"_photo{photo}"
                            images.append({"source": source, "image_id": image, "lesion_id": lesion,
                                "patient_id": patient, "split_group_id": patient, "target": target,
                                "diagnosis": diagnosis, "diagnosis_label_available": 1, "sha256": image,
                                "image_path": image+".jpg", "width": 600, "height": 450,
                                "study_role": "fit", "original_fold": 2+fold, "age_approx": 55.})
    return pd.DataFrame(images), pd.DataFrame(predictions)


def historical_fixture(root):
    fit, predictions = fixture()
    directory = root/"original/audit"
    directory.mkdir(parents=True)
    paths = []
    def save(name, value):
        path = directory/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, pd.DataFrame):
            value.to_csv(path, index=False)
        else:
            path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        paths.append(path)
        return audit.prior.sha256_file(path)
    manifest = root/"original/base_training_manifest.csv"
    fit.to_csv(manifest, index=False)
    paths.append(manifest)
    plan_sha = save("audit_plan.json", {"fitting_only": True})
    save("fit_manifest.csv", fit)
    save("oof_predictions.csv", predictions)
    described = predictions.copy()
    described["false_positive"] = described.target.eq(0)&described.prediction.eq(1)
    described["false_negative"] = described.target.eq(1)&described.prediction.eq(0)
    save("audited_lesions.csv", described)
    save("audit_report.json", {"labels_modified": False, "image_files_modified": False, "outer_validation_or_test_used": False})
    folds = []
    for fold in (0, 1):
        oof_groups = set(predictions.loc[predictions.oof_fold.eq(fold)].split_group_id)
        other = sorted(set(fit.split_group_id)-oof_groups)
        roles = {"training": set(other[2:]), "selection": set(other[:2]), "scored": oof_groups}
        spec = {"fold": fold, "initialization": "imagenet"}
        for role, names in roles.items():
            filename = f"fold_{fold}/{role}_manifest.csv"
            save(filename, fit.loc[fit.split_group_id.isin(names)])
            spec[role+"_manifest"] = filename
        spec["training_complete_path"] = f"fold_{fold}/training_complete.json"
        spec["training_complete_sha256"] = save(spec["training_complete_path"], {"status": "complete"})
        spec["oof_inference_complete_sha256"] = save(f"fold_{fold}/oof/inference_complete.json", {"status": "complete"})
        folds.append(spec)
    save("oof_evidence.json", {"prediction_provider": "fresh_imagenet_b1_group_oof", "project_warm_start": False,
        "audit_plan_sha256": plan_sha, "folds": folds})
    save("audit_complete.json", {"status": "complete", "input_sha256": {name: audit.prior.sha256_file(directory/name)
        for name in ("audit_plan.json", "fit_manifest.csv", "oof_predictions.csv", "oof_evidence.json")},
        "outputs_sha256": {name: audit.prior.sha256_file(directory/name) for name in ("audited_lesions.csv", "audit_report.json")}})
    verifier = root/"original/final_verification.json"
    verifier.write_text(json.dumps({"status": "passed", "issues": [],
        "checked_sha256": {str(path): audit.prior.sha256_file(path) for path in paths}}), encoding="utf-8")
    return manifest, directory, verifier


class PositiveTailAuditTests(unittest.TestCase):
    def setUp(self):
        scratch = audit.ROOT/"artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_mean_per_lesion_bce_and_within_fold_floor_rule(self):
        fit, predictions = fixture()
        weights = audit.derive_positive_group_weights(fit, predictions)
        selected = weights.loc[weights.selected]
        self.assertEqual(len(selected), 4)
        self.assertTrue(selected.split_group_id.str.endswith("patient0").all())
        self.assertTrue(selected.positive_lesion_count.eq(2).all())
        np.testing.assert_allclose(selected.mean_positive_bce, (-np.log(.01)-np.log(.99))/2)
        self.assertTrue(weights.groupby(["source", "oof_fold"]).selected.sum().eq(1).all())
        self.assertTrue(weights.group_weight.eq(weights.weight).all())
        shuffled = audit.derive_positive_group_weights(fit.sample(frac=1, random_state=1), predictions.sample(frac=1, random_state=2))
        pd.testing.assert_frame_equal(weights, shuffled)

    def test_zero_one_clipping_and_identity_tie_break(self):
        fit, predictions = fixture()
        positives = predictions.target.eq(1)
        predictions.loc[positives, "direct_probability"] = 0.
        predictions.loc[positives, "prediction"] = 0
        weights = audit.derive_positive_group_weights(fit, predictions)
        np.testing.assert_allclose(weights.mean_positive_bce, -np.log(1e-7))
        self.assertTrue(weights.loc[weights.selected].split_group_id.str.endswith("patient0").all())
        predictions.loc[positives, "direct_probability"] = 1.
        predictions.loc[positives, "prediction"] = 1
        weights = audit.derive_positive_group_weights(fit, predictions)
        np.testing.assert_allclose(weights.mean_positive_bce, -np.log(1-1e-7))

    def test_roles_duplicate_ids_labels_and_cross_fold_groups_fail(self):
        for kind in ("fit_role", "original_fold", "oof_role", "duplicate", "label", "group_fold", "probability"):
            fit, predictions = fixture()
            if kind == "fit_role": fit.loc[0, "study_role"] = "scored"
            elif kind == "original_fold": fit.loc[0, "original_fold"] = 0
            elif kind == "oof_role": predictions.loc[0, "study_role"] = "scored"
            elif kind == "duplicate": predictions = pd.concat([predictions, predictions.iloc[:1]])
            elif kind == "label": predictions.loc[0, "target"] = 1
            elif kind == "group_fold": predictions.loc[0, "oof_fold"] = 1
            else: predictions.loc[0, "direct_probability"] = np.nan
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                audit.derive_positive_group_weights(fit, predictions)

    def test_audit_exposure_and_agreement_are_descriptive_with_fixed_guards(self):
        report, weights = audit.derive_audit(*fixture())
        self.assertTrue(all(report["guards"].values()))
        self.assertTrue(report["rule"]["coverage_is_descriptive_not_a_performance_gate"])
        self.assertEqual(report["planned_budget"]["total_draws"], 24000)
        self.assertEqual(report["control_source_weights"], report["candidate_source_weights"])
        self.assertTrue(all(x["expected_multiplier"] <= 2 for x in report["expected_group_exposure"]))
        self.assertEqual(report["two_head_agreement"]["false_negative_melanoma_auxiliary_argmax"], {"NV": 12})
        self.assertFalse(report["oof_summary"]["new_thresholds_fitted"])
        self.assertEqual(sum(x["selected_groups"] for x in report["selection_coverage"]), int(weights.selected.sum()))

    def test_verified_historical_oof_tree_and_immutable_new_outputs(self):
        manifest, directory, verifier = historical_fixture(self.root)
        output = self.root/"new_audit"
        result = audit.audit_files(manifest, directory, output, verifier)
        self.assertFalse(result["training_launched"])
        self.assertTrue(result["historical_fitting_oof_predictions_read"])
        self.assertGreater(len(result["inputs_sha256"]), 15)
        for name, sha in result["outputs_sha256"].items():
            self.assertEqual(audit.prior.sha256_file(output/name), sha)
        with self.assertRaises(FileExistsError):
            audit.audit_files(manifest, directory, output, verifier)

    def test_changed_oof_or_missing_independent_proof_rejected(self):
        manifest, directory, verifier = historical_fixture(self.root)
        prediction = directory/"oof_predictions.csv"
        prediction.write_text(prediction.read_text().replace("0.01", "0.02", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checked hash"):
            audit.load_verified_evidence(manifest, directory, verifier)
        record = json.loads(verifier.read_text())
        record["status"] = "failed"
        verifier.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "passed independent"):
            audit.load_verified_evidence(manifest, directory, verifier)

    def test_transitive_completion_bindings_from_verified_oof_evidence(self):
        manifest, directory, verifier = historical_fixture(self.root)
        record = json.loads(verifier.read_text())
        nested = [directory/f"fold_{fold}"/name for fold in (0, 1)
                  for name in ("training_complete.json", "oof/inference_complete.json")]
        for path in nested:
            record["checked_sha256"].pop(str(path))
        verifier.write_text(json.dumps(record), encoding="utf-8")
        _, _, inputs = audit.load_verified_evidence(manifest, directory, verifier)
        self.assertTrue(all(str(path) in inputs for path in nested))
        nested[0].write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checked hash"):
            audit.load_verified_evidence(manifest, directory, verifier)


if __name__ == "__main__":
    unittest.main()
