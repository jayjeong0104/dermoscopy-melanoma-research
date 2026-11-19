from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from prepare_siim_diversity import (
    SOURCE, build_study_frames, clean_siim_rows, partition_groups,
    validate_frame, verify_image_row, verify_images,
)


def row(source, image, group, target, patient=None):
    return dict(source=source, image_id=image, lesion_id=source+"::"+image,
        source_lesion_id=image, split_group_id=group, patient_id=patient,
        sha256=hashlib.sha256(image.encode()).hexdigest(), image_path="/unopened/"+image+".jpg",
        target=target, melanoma_label=target, melanoma_target=target,
        diagnosis="MEL" if target else "NV", diagnosis_label_available=1,
        diagnosis_method="histopathology", width=640, height=480, file_size=12)


def fixture():
    records, folds = [], []
    for source in ("BCN20000", "DERM12345", "HAM10000"):
        for fold in range(5):
            for target in (0, 1):
                for k in range(4 if fold >= 2 else 2):
                    image = f"{source}_{fold}_{target}_{k}"
                    group = source+"::"+image
                    records.append(row(source, image, group, target, group if source == "DERM12345" else None))
                    folds.append(dict(split_group_id=group, fold=fold))
    extras, extra_folds = [], []
    for k, fold in enumerate((2, 3, 4, 2, 3, 4)):
        image, patient = f"SIIM_{k}", SOURCE+"::IP_"+str(k)
        extras.append(row(SOURCE, image, patient, k % 2, patient))
        extra_folds.append(dict(split_group_id=patient, fold=fold))
    return pd.DataFrame(records), pd.DataFrame(folds), pd.DataFrame(extras), pd.DataFrame(extra_folds)


class StudyPartitionTests(unittest.TestCase):
    def test_original_validation_excluded_from_training_and_test_preserved(self):
        base, folds, siim, siim_folds = fixture()
        partitions = partition_groups(base, folds, siim, siim_folds)
        frames = build_study_frames(base, siim, partitions)
        original = base.merge(folds, on="split_group_id")
        original_val_ids = set(original.loc[original.fold.eq(1), "image_id"])
        original_test_ids = set(original.loc[original.fold.eq(0), "image_id"])
        self.assertFalse(original_val_ids & set(frames["augmented_training_manifest"].image_id))
        actual_test = frames["augmented_training_manifest"].query("study_role == 'protected_test'")
        self.assertEqual(set(actual_test.image_id), original_test_ids)
        self.assertEqual(set(frames["calibration_manifest"].image_id) | set(frames["scored_manifest"].image_id), original_val_ids)
        self.assertFalse(set(frames["calibration_manifest"].split_group_id) & set(frames["scored_manifest"].split_group_id))
        self.assertTrue(partitions.loc[partitions.source.eq(SOURCE), "study_role"].eq("fit").all())
        self.assertTrue(partitions.loc[partitions.study_role.eq("model_selection"), "fold"].eq(5).all())

    def test_partition_deterministic_and_originals_unchanged(self):
        base, folds, siim, siim_folds = fixture()
        original_base, original_folds = base.copy(deep=True), folds.copy(deep=True)
        first = partition_groups(base, folds, siim, siim_folds)
        second = partition_groups(base.sample(frac=1, random_state=19), folds, siim, siim_folds)
        pd.testing.assert_frame_equal(first, second)
        build_study_frames(base, siim, first)
        pd.testing.assert_frame_equal(base, original_base)
        pd.testing.assert_frame_equal(folds, original_folds)

    def test_siim_holdout_assignment_rejected(self):
        base, folds, siim, siim_folds = fixture()
        siim_folds.loc[0, "fold"] = 1
        with self.assertRaisesRegex(ValueError, "training-only"):
            partition_groups(base, folds, siim, siim_folds)

    def test_cross_source_exact_duplicate_rejected(self):
        base, folds, siim, siim_folds = fixture()
        siim.loc[0, "sha256"] = base.sha256.iloc[0]
        partitions = partition_groups(base, folds, siim, siim_folds)
        with self.assertRaisesRegex(ValueError, "exact hashes"):
            build_study_frames(base, siim, partitions)

    def test_patient_crossing_roles_rejected(self):
        base, folds, siim, siim_folds = fixture()
        partitions = partition_groups(base, folds, siim, siim_folds)
        derm = base[base.source.eq("DERM12345")]
        val_group = partitions.query("source == 'DERM12345' and study_role == 'calibration'").split_group_id.iloc[0]
        score_group = partitions.query("source == 'DERM12345' and study_role == 'scored'").split_group_id.iloc[0]
        base.loc[base.split_group_id.isin([val_group, score_group]), "patient_id"] = "same_patient"
        with self.assertRaisesRegex(ValueError, "patient crosses"):
            build_study_frames(base, siim, partitions)


class SiimLabelTests(unittest.TestCase):
    def make_labels(self):
        official = pd.DataFrame([
            dict(image_name="ISIC_a", patient_id="IP_a", lesion_id="IL_a", diagnosis="melanoma", target=1),
            dict(image_name="ISIC_b", patient_id="IP_b", lesion_id="IL_b", diagnosis="unknown", target=0),
        ])
        retained = pd.DataFrame([row(SOURCE, "ISIC_a", SOURCE+"::IP_a", 1, SOURCE+"::IP_a"),
                                 row(SOURCE, "ISIC_b", SOURCE+"::IP_b", 0, SOURCE+"::IP_b")])
        retained["source_lesion_id"] = ["IL_a", "IL_b"]
        retained["lesion_id"] = [SOURCE+"::IL_a", SOURCE+"::IL_b"]
        retained.loc[1, "diagnosis"] = "UNKNOWN"
        retained.loc[1, "diagnosis_label_available"] = 0
        return retained, official

    def test_explicit_binary_unknown_mask_and_original_provenance_preserved(self):
        retained, official = self.make_labels()
        result = clean_siim_rows(retained, official)
        self.assertEqual(result.target.tolist(), [1, 0])
        self.assertEqual(result.melanoma_label.tolist(), [1, 0])
        self.assertEqual(result.diagnosis_label_available.tolist(), [1, 0])
        self.assertEqual(result.original_siim_diagnosis.tolist(), ["melanoma", "unknown"])
        self.assertTrue(result.diagnosis_method.eq("official_challenge_ground_truth").all())
        self.assertTrue(retained.diagnosis_method.eq("histopathology").all())

    def test_fractional_raw_target_rejected_before_cast(self):
        retained, official = self.make_labels()
        official["target"] = [1., .1]
        with self.assertRaisesRegex(ValueError, "binary before"):
            clean_siim_rows(retained, official)

    def test_original_identity_disagreement_rejected(self):
        retained, official = self.make_labels()
        retained.loc[0, "patient_id"] = SOURCE+"::IP_different"
        with self.assertRaisesRegex(ValueError, "original identity"):
            clean_siim_rows(retained, official)

    def test_invented_unknown_supervision_rejected(self):
        retained, official = self.make_labels()
        retained.loc[1, "diagnosis_label_available"] = 1
        with self.assertRaisesRegex(ValueError, "mask changed"):
            clean_siim_rows(retained, official)


class ActualByteTests(unittest.TestCase):
    def test_actual_sha_checked_even_when_size_and_timestamp_match(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "image.jpg"
            path.write_bytes(b"firstimage!!")
            record = row("X", "i", "g", 0)
            record.update(image_path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), file_size=path.stat().st_size, study_role="fit")
            result = verify_image_row(record)
            self.assertEqual(result["actual_sha256"], record["sha256"])
            before = path.stat()
            path.write_bytes(b"otherimage!!")
            import os
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "bytes differ"):
                verify_image_row(record)

    def test_preparation_never_opens_validation_or_test_images(self):
        for role in ("calibration", "scored", "protected_test"):
            record = row("X", "i", "g", 0)
            record["study_role"] = role
            with self.assertRaisesRegex(ValueError, "must not open"):
                verify_images(pd.DataFrame([record]), Path("/not_created"))


if __name__ == "__main__":
    unittest.main()
