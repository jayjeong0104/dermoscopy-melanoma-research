"""CPU-only checks for fitting-only source allocation and unchanged conditionals."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import controlled_sampling as sampling
from source_allocation_audit import (audit_files, derive_lesion_source_weights,
    derive_source_allocation, fitting_frame, load_fitting_metadata, sha256_file)


def fixture():
    rows = []
    def lesion(source, target, patient, name, photos=1):
        for photo in range(photos):
            rows.append({"source": source, "image_id": f"{name}_{photo}", "sha256": f"hash_{name}_{photo}",
                "image_path": f"{name}_{photo}.jpg", "lesion_id": name, "patient_id": patient,
                "split_group_id": f"{source}::{patient or name}", "target": target,
                "diagnosis": "MEL" if target else "NV", "diagnosis_label_available": 1,
                "width": 640, "height": 480, "study_role": "fit", "original_fold": 2,
                "age_approx": 55.})
    lesion("DERM12345", 1, "p1", "d1", 2)
    lesion("DERM12345", 1, "p1", "d2")
    lesion("DERM12345", 0, "p1", "d3")
    lesion("DERM12345", 0, "p2", "d4", 3)
    lesion("DERM12345", 0, "p2", "d5")
    lesion("HAM10000", 1, None, "h1")
    lesion("HAM10000", 1, None, "h2")
    lesion("HAM10000", 0, None, "h3", 2)
    lesion("HAM10000", 0, None, "h4")
    return pd.DataFrame(rows)


class SourceAllocationAuditTests(unittest.TestCase):
    def test_lesion_count_source_mass_does_not_count_repeated_photos(self):
        frame = fixture()
        weights = derive_lesion_source_weights(frame)
        self.assertEqual(weights, {"0": {"DERM12345": .6, "HAM10000": .4},
                                   "1": {"DERM12345": .5, "HAM10000": .5}})
        control = sampling.derive_base_source_weights(frame)
        self.assertAlmostEqual(control["1"]["DERM12345"], 1 / 3)
        self.assertAlmostEqual(control["0"]["DERM12345"], .5)

    def test_only_source_mass_changes_and_exact_stage_quota_is_preserved(self):
        frame = fixture()
        audit = derive_source_allocation(frame, total_draws=96)
        self.assertTrue(all(audit["guards"].values()))
        canonical = fitting_frame(frame)
        p0 = sampling.expected_probabilities(canonical, audit["control_source_weights"])
        p1 = sampling.expected_probabilities(canonical, audit["candidate_source_weights"])
        for (source, target), group in canonical.groupby(["source", "target"]):
            np.testing.assert_allclose(p0[group.index] / p0[group.index].sum(),
                                       p1[group.index] / p1[group.index].sum())
        for arm in ("control", "candidate"):
            report = audit["planned_schedule_exposure"][arm]
            self.assertEqual(report["draws"], 96)
            self.assertEqual(sum(x["draws"] for x in report["class_source"] if x["target"] == 1), 24)
            for stage, count in (("head", 32), ("finetune", 64)):
                quotas = audit["planned_stage_quotas"][arm][stage]
                self.assertEqual(sum(x["draws"] for x in quotas), count)
                self.assertEqual(sum(x["draws"] for x in quotas if x["target"] == 1), count // 4)

    def test_training_filter_discards_other_roles_before_statistics(self):
        frame = fixture()
        protected = frame.iloc[:1].assign(study_role="protected_test", original_fold=0,
            image_id="protected", source="DO_NOT_USE", target=123)
        selection = protected.assign(study_role="model_selection", original_fold=3)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "manifest.csv"
            pd.concat([frame, protected, selection]).to_csv(path, index=False)
            filtered = load_fitting_metadata(path)
            self.assertEqual(len(filtered), len(frame))
            self.assertEqual(derive_lesion_source_weights(filtered), derive_lesion_source_weights(frame))

    def test_role_fold_and_known_group_crossings_fail_closed(self):
        frame = fixture()
        bads = [frame.drop(columns="study_role"), frame.assign(study_role="model_selection"),
                frame.assign(original_fold=1), frame.assign(original_fold=0)]
        bad = frame.copy(); bad.loc[0, "split_group_id"] = "changed"; bads.append(bad)
        bad = frame.copy(); bad.loc[0, "original_fold"] = 3; bads.append(bad)
        bad = frame.copy(); bad.loc[0, "patient_id"] = "different"; bads.append(bad)
        for bad in bads:
            with self.subTest(bad=bad.iloc[0].to_dict()), self.assertRaises(ValueError):
                derive_source_allocation(bad, total_draws=96)

    def test_reordering_does_not_change_audit_or_counting(self):
        expected = derive_source_allocation(fixture(), total_draws=96)
        actual = derive_source_allocation(fixture().sample(frac=1., random_state=3), total_draws=96)
        self.assertEqual(actual, expected)

    def test_effective_units_and_multi_class_patient_ratios_are_aggregated(self):
        frame = fixture()
        audit = derive_source_allocation(frame, total_draws=96)
        canonical = fitting_frame(frame)
        canonical["p0"] = sampling.expected_probabilities(canonical, audit["control_source_weights"])
        canonical["p1"] = sampling.expected_probabilities(canonical, audit["candidate_source_weights"])
        masses = canonical.groupby("patient_unit")[["p0", "p1"]].sum()
        expected = 1. / np.square(masses.p1).sum()
        summary = audit["expected_mass_summaries"]["all_classes"]["patient_units"]
        self.assertAlmostEqual(summary["candidate"]["effective_units_conditional"], expected)
        self.assertAlmostEqual(summary["candidate_to_control_ratio"]["maximum"], (masses.p1 / masses.p0).max())
        self.assertTrue(next(x for x in audit["source_class_counts"] if x["source"] == "DERM12345")["recorded_lesion_is_image_proxy"])

    def test_invalid_budget_and_missing_age_are_rejected(self):
        for draws in (0, 25, True, 24.0):
            with self.assertRaises(ValueError): derive_source_allocation(fixture(), draws)
        with self.assertRaises(ValueError): derive_source_allocation(fixture().drop(columns="age_approx"), 96)

    def test_artifact_hashes_and_nonoverwrite_guard(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            fixture().to_csv(manifest, index=False)
            completed = audit_files(manifest, root / "audit")
            self.assertFalse(completed["training_launched"])
            self.assertEqual(completed["files"], completed["outputs_sha256"])
            for name, sha in completed["files"].items():
                self.assertEqual(sha256_file(root / "audit" / name), sha)
            report = json.loads((root / "audit/source_allocation_audit.json").read_text())
            self.assertFalse(report["input"]["non_fitting_rows_used_for_statistics"])
            self.assertTrue(report["training_only"])
            self.assertFalse(report["scored_or_calibration_data_used"])
            with self.assertRaises(FileExistsError): audit_files(manifest, root / "audit")


if __name__ == "__main__":
    unittest.main()
