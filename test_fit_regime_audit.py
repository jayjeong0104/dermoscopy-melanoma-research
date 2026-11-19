import copy
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

import fit_regime_audit as audit
from controlled_sampling import make_policy
from foundation_common import save_json


def frame():
    rows = []
    for s, source in enumerate(audit.SOURCES):
        for target in (0, 1):
            for i in range(5):
                uid = 100*s + 10*target + i
                rows.append(dict(source=source, image_id=f"img{uid}", lesion_id=f"lesion{uid}", split_group_id=f"group{uid}", patient_id=np.nan,
                    image_path=f"C:/image{uid}.jpg", sha256=f"{uid:064x}", target=target,
                    diagnosis="MEL" if target else "NV", diagnosis_label_available=1, width=600, height=450,
                    study_role="fit", original_fold=2, direct_probability=.8 if target else .1))
    return pd.DataFrame(rows)


class FitRegimeTests(unittest.TestCase):
    def test_rejects_protected_role_and_original_validation_fold(self):
        f = frame()
        for column, value in [("study_role", "protected_test"), ("original_fold", 1), ("source", "HIBA")]:
            wrong = f.copy(); wrong.loc[0, column] = value
            with self.assertRaises(ValueError): audit.validate_frame(wrong, "fit")
        with self.assertRaises(ValueError): audit.validate_frame(f, "test")

    def test_fit_selection_roles_are_not_interchangeable(self):
        with self.assertRaises(ValueError): audit.validate_frame(frame(), "selection")
        f = frame(); f["study_role"] = "model_selection"
        self.assertEqual(len(audit.validate_frame(f, "selection")), len(f))

    def test_conflicting_targets_rejected(self):
        f = frame(); f.loc[0, "target"] = 1
        with self.assertRaises(ValueError): audit.validate_frame(f, "fit")

    def test_unknown_auxiliary_retains_binary_negative_label(self):
        f = frame(); f.loc[0, "diagnosis"] = "UNKNOWN"; f.loc[0, "diagnosis_label_available"] = 0
        preserved = audit.validate_frame(f, "fit")
        row = preserved.loc[preserved.diagnosis.eq("UNKNOWN")].iloc[0]
        self.assertEqual(row.target, 0)
        self.assertEqual(row.diagnosis_label_available, 0)
        f.loc[0, "diagnosis_label_available"] = 1
        with self.assertRaises(ValueError): audit.validate_frame(f, "fit")

    def test_batch_is_callback_batch_not_final_worker_batch(self):
        self.assertEqual(audit.BATCH_SIZE, 4)
        self.assertNotEqual(audit.BATCH_SIZE, 2)

    def test_exposure_uses_only_selected_prefix(self):
        f = frame()
        weights = {str(t): {s: 1/3 for s in audit.SOURCES} for t in (0, 1)}
        p = make_policy(f, weights, seed=42, head_epochs=2, fine_tune_epochs=4, steps_per_epoch=1000, batch_size=4, metadata_age_median=55)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"policy.json"; save_json(path, p)
            exposed, _ = audit.reconstruct_exposure(f, path)
        self.assertEqual(int(exposed.selected_checkpoint_image_draws.sum()), 20000)
        manual = np.bincount(np.r_[p["stages"]["head"]["draw_indices"],p["stages"]["finetune"]["draw_indices"][:12000]], minlength=len(f))
        canonical = f.sort_values(["source", "image_id"]).reset_index(drop=True)
        expected = dict(zip(canonical.image_id, manual))
        self.assertEqual(dict(zip(exposed.image_id, exposed.selected_checkpoint_image_draws)), expected)

    def test_metrics_fixed_threshold_and_known_losses(self):
        f = frame()
        m = audit.metrics(f)
        self.assertEqual(m["sensitivity"], 1)
        self.assertEqual(m["specificity"], 1)
        self.assertAlmostEqual(m["BCE"], (-np.log(.9)-np.log(.8))/2)
        self.assertEqual(m["confusion_matrix"], [[15,0],[0,15]])
        self.assertEqual(m["threshold"], audit.THRESHOLD)

    def test_standardization_ignores_source_class_replication(self):
        f = frame(); f.loc[f.source.eq("BCN20000"), "direct_probability"] = .4
        repeated = pd.concat([f, *[f.loc[f.source.eq("BCN20000") & f.target.eq(0)]]*6], ignore_index=True)
        self.assertAlmostEqual(audit.standardized(f)["source_class_balanced_BCE"], audit.standardized(repeated)["source_class_balanced_BCE"])
        self.assertNotAlmostEqual(audit.metrics(f)["BCE"], audit.metrics(repeated)["BCE"])

    def test_source_class_absence_not_silently_zero_filled(self):
        f = frame(); f = f.loc[~(f.source.eq("BCN20000") & f.target.eq(1))]
        self.assertIsNone(audit.standardized(f))
        self.assertEqual(audit.bootstrap_gap(f, frame(), repetitions=4)["status"], "insufficient_source_class_support")

    def test_cluster_bootstrap_deterministic_and_gap_direction(self):
        f = frame(); s = frame(); s["study_role"] = "model_selection"; s["direct_probability"] = .5
        first = audit.bootstrap_gap(f, s, repetitions=30, seed=19)
        self.assertEqual(first, audit.bootstrap_gap(f, s, repetitions=30, seed=19))
        self.assertGreater(first["metrics"]["source_class_balanced_BCE"]["point"], 0)
        self.assertLess(first["metrics"]["macro_specificity"]["point"], 0)

    def test_single_class_auc_is_unavailable(self):
        f=frame(); f=f.loc[f.target.eq(0)]
        m=audit.metrics(f)
        self.assertIsNone(m["ROC_AUC"]); self.assertIsNone(m["average_precision"])

    def test_raw_extreme_score_order_preserved_for_auc(self):
        f = frame().iloc[:2].copy()
        f["target"] = [0, 1]
        f["direct_probability"] = [1e-9, 2e-9]
        m = audit.metrics(f)
        self.assertEqual(m["ROC_AUC"], 1.0)
        self.assertAlmostEqual(m["Brier"], ((1e-9)**2+(1-2e-9)**2)/2)

    def test_self_consistent_wrong_model_cache_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp); (output/"fit").mkdir()
            f = frame(); f.to_csv(output/"fit_manifest.csv", index=False)
            save_json(output/"audit_plan.json", {"inference": {"batch_size": 4}, "code_sha256": {}})
            save_json(output/"preparation_complete.json", {"status":"complete"})
            wrong_plan = {"model_sha256": "0"*64}
            save_json(output/"fit/inference_plan.json", wrong_plan)
            save_json(output/"fit/inference_complete.json", {"status":"complete", "plan_fingerprint":audit.fingerprint(wrong_plan), "outputs_sha256":{}})
            with patch.object(audit, "OUTPUT", output):
                with self.assertRaisesRegex(ValueError, "fixed current role/model/recipe"):
                    audit.verify_inference("fit")

    def test_runtime_is_pinned(self):
        self.assertEqual((audit.TF_VERSION, audit.KERAS_VERSION), ("2.21.0", "3.15.1"))


if __name__ == "__main__":
    unittest.main()
