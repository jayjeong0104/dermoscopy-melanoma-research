"""Leakage and identity guards for the fresh-model training-pool OOF audit."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from compare_model_runs import file_hash
import evaluate_training_only_audit_gpu as worker
import run_training_only_audit as driver


def fixture():
    rows = []
    for source in ("A", "B"):
        for target in (0, 1):
            for number in range(20):
                group = f"{source}_{target}_{number:02d}"
                for photo in range(2):
                    image = f"{group}_photo{photo}"
                    rows.append({"source": source, "image_id": image, "lesion_id": group,
                        "split_group_id": group, "target": target, "diagnosis": "MEL" if target else "NV",
                        "diagnosis_label_available": 1, "sha256": hashlib.sha256(image.encode()).hexdigest(),
                        "image_path": f"{image}.jpg", "patient_id": group, "width": 600, "height": 450,
                        "study_role": "fit", "original_fold": 2, "age_approx": 55,
                        "sex": "unknown", "anatom_site_general": "unknown"})
    return pd.DataFrame(rows)


class AuditFixture:
    def __enter__(self):
        self.stack = ExitStack()
        self.directory = Path(self.stack.enter_context(TemporaryDirectory(dir=driver.ROOT)))
        self.fold = self.directory / "fold_0"; self.fold.mkdir()
        self.frame = fixture()
        self.fit = self.directory / "fit_manifest.csv"
        self.frame.to_csv(self.fit, index=False)
        self.pieces = driver.audit_partitions(self.frame)[0]
        self.paths = {}
        for role, frame in self.pieces.items():
            path = self.fold / f"{role}_manifest.csv"
            frame.assign(audit_role=role).to_csv(path, index=False)
            self.paths[role] = path
        self.update_plan()
        self.stack.enter_context(patch.object(worker, "AUDIT_ROOT", self.directory))
        self.stack.enter_context(patch.object(worker, "ORIGINAL_FIT", self.fit))
        self.stack.enter_context(patch.object(worker, "ORIGINAL_FIT_SHA256", file_hash(self.fit)))
        return self

    def update_plan(self):
        files = [self.fit, *self.paths.values()]
        self.plan = {"input_sha256": {str(p.relative_to(driver.ROOT)): file_hash(p) for p in files}, "code_sha256": {}}
        (self.directory / "audit_plan.json").write_text(json.dumps(self.plan), encoding="utf-8")

    def make_model(self):
        self.run = self.fold / "training" / "run_fake"
        self.run.mkdir(parents=True)
        self.model = self.run / "best_head_model.keras"
        self.model.write_bytes(b"a selected fresh ImageNet checkpoint")
        self.model_sha = file_hash(self.model)
        policy = self.fold / "sampling_policy.json"; policy.write_text("{}")
        self.config = {"weights": "imagenet", "warm_start_model": None, "finalization_mode": "none",
            "sampling_policy_file_sha256": file_hash(policy)}
        (self.run / "run_config.json").write_text(json.dumps(self.config))
        for actual, expected in (("train", "train"), ("val", "selection"), ("test", "oof")):
            pd.read_csv(self.paths[expected]).to_csv(self.run / f"{actual}_split.csv", index=False)
        (self.fold / "selection.json").write_text(json.dumps({"selected": {
            "checkpoint": str(self.model), "sha256": self.model_sha}}))
        self.refresh_model_marker()

    def refresh_model_marker(self):
        files = [p for p in self.run.iterdir() if p.is_file()] + [self.fold / "selection.json"]
        (self.fold / "training_complete.json").write_text(json.dumps({"run_dir": str(self.run),
            "outputs_sha256": {str(p.relative_to(self.fold)): file_hash(p) for p in files}}))

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


class TrainingOnlyAuditTests(unittest.TestCase):
    def test_exact_grouped_oof_coverage_and_nested_selection_exclusion(self):
        frame = fixture()
        folds = driver.audit_partitions(frame)
        held = []
        for pieces in folds:
            sets = [set(pieces[role].split_group_id) for role in ("train", "selection", "oof")]
            for i in range(3):
                for j in range(i): self.assertFalse(sets[i] & sets[j])
            self.assertEqual(set.union(*sets), set(frame.split_group_id))
            for role, piece in pieces.items():
                self.assertTrue(piece.study_role.eq("fit").all())
                self.assertEqual(piece.groupby("split_group_id").size().min(), 2)
                self.assertEqual(set(piece.groupby("source").target.nunique()), {2})
            held.extend(pieces["oof"].image_id)
        self.assertEqual(sorted(held), sorted(frame.image_id))
        self.assertEqual(len(held), len(set(held)))

    def test_partition_deterministic_under_input_order(self):
        original = driver.audit_partitions(fixture())
        shuffled = driver.audit_partitions(fixture().sample(frac=1, random_state=7))
        for first, second in zip(original, shuffled):
            for role in first:
                pd.testing.assert_frame_equal(first[role].reset_index(drop=True), second[role].reset_index(drop=True))

    def test_original_selection_validation_test_or_unknown_roles_forbidden(self):
        frame = fixture()
        for role in ("selection", "model_selection", "calibration", "scored", "test"):
            bad = frame.copy(); bad.loc[0, "study_role"] = role
            with self.subTest(role=role), self.assertRaises(ValueError): driver.audit_partitions(bad)
        for fold in (0, 1, 5):
            bad = frame.copy(); bad.loc[0, "original_fold"] = fold
            with self.subTest(fold=fold), self.assertRaises(ValueError): driver.audit_partitions(bad)
        with self.assertRaises(ValueError): driver.audit_partitions(frame.iloc[:0])

    def test_partition_rejects_duplicate_images_crossed_lesions_sources_or_patients(self):
        frame = fixture()
        bads = [pd.concat([frame, frame.iloc[:1]])]
        bad = frame.copy(); bad.loc[0, "split_group_id"] = "other_group"; bads.append(bad)
        bad = frame.copy(); bad.loc[0, "source"] = "C"; bads.append(bad)
        bad = frame.copy(); bad.loc[bad.lesion_id.eq("A_0_01"), "patient_id"] = "A_0_00"; bads.append(bad)
        for bad in bads:
            with self.assertRaises(ValueError): driver.audit_partitions(bad)

    def test_worker_accepts_complete_heldout_groups_and_selection_only(self):
        with AuditFixture() as data:
            for role in ("selection", "oof"):
                actual = worker.load_study_manifest(data.paths[role])
                self.assertEqual(set(actual.image_id), set(data.pieces[role].image_id))
                self.assertTrue(actual.study_role.eq("audit_" + role).all())
            with self.assertRaisesRegex(ValueError, "Only training-pool"):
                worker.load_study_manifest(data.paths["train"])

    def test_worker_rejects_manifest_change_against_frozen_plan(self):
        with AuditFixture() as data:
            frame = pd.read_csv(data.paths["oof"])
            frame.loc[0, "target"] = 1 - frame.loc[0, "target"]
            frame.to_csv(data.paths["oof"], index=False)
            with self.assertRaisesRegex(ValueError, "Study input changed"):
                worker.load_study_manifest(data.paths["oof"])

    def test_worker_rejects_original_role_or_fold_even_with_new_binding(self):
        for column, value in (("study_role", "scored"), ("original_fold", 0),
                ("original_fold", 1), ("audit_role", "train")):
            with self.subTest(column=column, value=value), AuditFixture() as data:
                frame = pd.read_csv(data.paths["oof"]); frame.loc[0, column] = value
                frame.to_csv(data.paths["oof"], index=False); data.update_plan()
                with self.assertRaisesRegex(ValueError, "cannot enter audit"):
                    worker.load_study_manifest(data.paths["oof"])

    def test_worker_requires_identical_fit_labels_paths_and_hashes(self):
        for column, value in (("target", 9), ("image_path", "other.jpg"), ("sha256", "f" * 64)):
            with self.subTest(column=column), AuditFixture() as data:
                frame = pd.read_csv(data.paths["oof"]); frame.loc[0, column] = value
                frame.to_csv(data.paths["oof"], index=False); data.update_plan()
                with self.assertRaisesRegex(ValueError, "differs from frozen"):
                    worker.load_study_manifest(data.paths["oof"])

    def test_worker_rejects_incomplete_group_and_duplicate_image(self):
        with AuditFixture() as data:
            frame = pd.read_csv(data.paths["oof"])
            frame.iloc[1:].to_csv(data.paths["oof"], index=False); data.update_plan()
            with self.assertRaisesRegex(ValueError, "complete held-out groups"):
                worker.load_study_manifest(data.paths["oof"])
        with AuditFixture() as data:
            frame = pd.read_csv(data.paths["oof"])
            pd.concat([frame, frame.iloc[:1]]).to_csv(data.paths["oof"], index=False); data.update_plan()
            with self.assertRaises(ValueError): worker.load_study_manifest(data.paths["oof"])

    def test_worker_rejects_any_fitting_selection_oof_overlap(self):
        for first, second in (("train", "selection"), ("train", "oof"), ("selection", "oof")):
            with self.subTest(pair=(first, second)), AuditFixture() as data:
                before = pd.read_csv(data.paths[first]); added = pd.read_csv(data.paths[second]).iloc[:1]
                pd.concat([before, added]).to_csv(data.paths[first], index=False); data.update_plan()
                with self.assertRaisesRegex(ValueError, "identity overlap"):
                    worker.load_study_manifest(data.paths["oof"])

    def test_worker_rejects_wrong_directory_and_nonselected_checkpoint_hash_before_tf(self):
        with AuditFixture() as data:
            with self.assertRaisesRegex(ValueError, "outside frozen"):
                worker.load_study_manifest(data.directory / "oof_manifest.csv")
            run = data.fold / "training" / "run_fake"; run.mkdir(parents=True)
            model = run / "best_head_model.keras"; model.write_bytes(b"checkpoint")
            with self.assertRaises(ValueError):
                worker.infer(model, run, data.paths["oof"], data.fold / "infer", expected_model_sha256="0" * 64)

    def test_probability_validation_rejects_partial_nonfinite_or_wrong_diagnosis_axis(self):
        valid = np.column_stack([np.array([.3, .9]), np.full((2, 8), 1/8)])
        self.assertEqual(worker.validate_probabilities(valid, 2).shape, (2, 9))
        for bad in (valid[:1], np.full((2, 9), np.nan), valid * 2, valid[:, :-1]):
            with self.assertRaises(ValueError): worker.validate_probabilities(bad, 2)

    def test_model_bound_to_all_three_actual_split_files_and_selection(self):
        with AuditFixture() as data:
            data.make_model()
            bindings = worker.verify_model_partition(data.run, data.paths["oof"], data.model, data.model_sha)
            self.assertEqual(len(bindings), 8)
            for path, sha in bindings.items(): self.assertEqual(file_hash(data.directory / path), sha)

    def test_model_with_actual_heldout_exposure_or_wrong_partition_rejected(self):
        for actual in ("train", "val", "test"):
            with self.subTest(actual=actual), AuditFixture() as data:
                data.make_model()
                path = data.run / f"{actual}_split.csv"
                frame = pd.read_csv(path)
                frame.loc[0, "image_id"] = "unapproved_or_wrong_patient"
                frame.to_csv(path, index=False)
                # Even a self-consistent completion marker cannot authorize a wrong partition.
                data.refresh_model_marker()
                with self.assertRaisesRegex(ValueError, "identities differ"):
                    worker.verify_model_partition(data.run, data.paths["oof"], data.model, data.model_sha)

    def test_model_requires_fresh_initialization_and_no_test_finalization(self):
        for field, value in (("weights", None), ("warm_start_model", "historical.keras"),
                ("finalization_mode", "full"), ("sampling_policy_file_sha256", "0" * 64)):
            with self.subTest(field=field), AuditFixture() as data:
                data.make_model()
                config = data.config.copy(); config[field] = value
                (data.run / "run_config.json").write_text(json.dumps(config)); data.refresh_model_marker()
                with self.assertRaises(ValueError):
                    worker.verify_model_partition(data.run, data.paths["oof"], data.model, data.model_sha)

    def test_model_requires_explicit_hash_selected_path_and_unchanged_marker(self):
        with AuditFixture() as data:
            data.make_model()
            for sha in (None, "0" * 64):
                with self.assertRaises(ValueError):
                    worker.verify_model_partition(data.run, data.paths["oof"], data.model, sha)
            (data.fold / "selection.json").write_text(json.dumps({"selected": {
                "checkpoint": str(data.run / "not_selected.keras"), "sha256": data.model_sha}}))
            with self.assertRaisesRegex(ValueError, "Completed artifact changed"):
                worker.verify_model_partition(data.run, data.paths["oof"], data.model, data.model_sha)
            data.refresh_model_marker()
            with self.assertRaisesRegex(ValueError, "different model"):
                worker.verify_model_partition(data.run, data.paths["oof"], data.model, data.model_sha)

    def test_model_from_other_fold_or_directory_rejected(self):
        with AuditFixture() as data:
            data.make_model()
            with self.assertRaisesRegex(ValueError, "held-out fold"):
                worker.verify_model_partition(data.run, data.directory / "fold_1" / "oof_manifest.csv",
                    data.model, data.model_sha)


if __name__ == "__main__":
    unittest.main()
