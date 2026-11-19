"""Loss-only matching, independent fitting-view arithmetic and gradient gates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import verify_bcn_binary_study as check


class BinaryVerifierTests(unittest.TestCase):
    def setUp(self):
        scratch = check.ROOT / "artifacts/test_scratch"; scratch.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=scratch); self.output = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def recipes(self):
        control = {"diagnosis_loss_weight": .25, "image_size": 300, "seed": 42,
            "risk_loss": "bce", "output_root": "old", "sampling_policy_file": "old"}
        candidate = dict(control, diagnosis_loss_weight=0., output_root="new", sampling_policy_file="new",
            auxiliary_treatment="zero_auxiliary_loss_v1", auxiliary_training_wrapper_sha256="0"*64)
        return control, candidate

    def test_exact_single_loss_ablation_allowed(self):
        self.assertTrue(check.matched_configs(*self.recipes()))

    def test_nonzero_reweighting_and_changed_control_rejected(self):
        control, candidate = self.recipes(); candidate["diagnosis_loss_weight"] = .1
        self.assertFalse(check.matched_configs(control, candidate))
        candidate["diagnosis_loss_weight"] = 0; control["diagnosis_loss_weight"] = .1
        self.assertFalse(check.matched_configs(control, candidate))

    def test_architecture_seed_preprocessing_or_risk_loss_changes_rejected(self):
        for key, value in (("image_size", 384), ("seed", 137), ("risk_loss", "focal"), ("border_treatment", "trim")):
            control, candidate = self.recipes(); candidate[key] = value
            self.assertFalse(check.matched_configs(control, candidate), key)

    def test_candidate_identity_and_hash_are_required(self):
        _, candidate = self.recipes(); verifier = check.BCNBinaryVerifier(self.output)
        with patch.object(verifier, "binding", return_value=True) as binding:
            verifier.auxiliary_recipe(candidate, "candidate")
            binding.assert_called_once_with(check.ROOT / "train_bcn_binary.py", "0"*64, "Binary training wrapper changed.")
        self.assertEqual(verifier.issues, [])
        candidate["auxiliary_treatment"] = "different"
        with patch.object(verifier, "binding", return_value=True):
            verifier.auxiliary_recipe(candidate, "candidate")
        self.assertIn("Candidate auxiliary treatment differs.", verifier.issues)

    def test_control_cannot_use_auxiliary_wrapper_or_preprocessing(self):
        control, _ = self.recipes(); verifier = check.BCNBinaryVerifier(self.output)
        verifier.auxiliary_recipe(control, "control"); self.assertEqual(verifier.issues, [])
        control.update(auxiliary_treatment="zero_auxiliary_loss_v1", border_treatment="trim")
        verifier.auxiliary_recipe(control, "control")
        self.assertIn("Control gained candidate auxiliary treatment.", verifier.issues)
        self.assertIn("Binary experiment unexpectedly changed image preprocessing.", verifier.issues)

    def test_inference_uses_original_path_and_rejects_border_adapter(self):
        (self.output / "inference_plan.json").write_text(json.dumps({"border_treatment": "trim"}))
        verifier = check.BCNBinaryVerifier(self.output)
        with patch.object(check.SourceVerifier, "image_aggregation", return_value=("raw", "images")) as method:
            self.assertEqual(verifier.image_aggregation(self.output, "manifest", "sha", "scoring"), ("raw", "images"))
            method.assert_called_once()
        self.assertIn("Binary inference unexpectedly changed preprocessing.", verifier.issues)

    def test_view_counts_use_logit_mean_and_inclusive_threshold(self):
        images = pd.DataFrame([{"source": "BCN", "lesion_id": "a", "direct_probability": x} for x in (.2, .8)])
        lesions = pd.DataFrame([{"source": "BCN", "lesion_id": "a", "audit_threshold": .2}])
        value = check.independent_view_counts(images, lesions)[("BCN", "a")]
        self.assertAlmostEqual(value["direct_probability"], .5)
        self.assertEqual((value["positive_views"], value["nviews"]), (2, 2))
        images.direct_probability = [0., 1.]
        value = check.independent_view_counts(images, lesions)[("BCN", "a")]
        self.assertAlmostEqual(value["direct_probability"], .5)
        self.assertEqual(value["positive_views"], 1)

    def test_missing_group_or_nonfinite_view_is_rejected(self):
        images = pd.DataFrame([{"source": "BCN", "lesion_id": "a", "direct_probability": .3}])
        lesions = pd.DataFrame([{"source": "BCN", "lesion_id": "b", "audit_threshold": .2}])
        with self.assertRaisesRegex(ValueError, "coverage"):
            check.independent_view_counts(images, lesions)
        images.direct_probability = float("nan")
        with self.assertRaisesRegex(ValueError, "probability"):
            check.independent_view_counts(images, lesions)

    def gradient(self, q=-.25, ratio=.5):
        return {"valid": True, "binary_norm": 2., "weighted_aux_norm": 2*ratio,
            "cosine": q/ratio, "q": q, "conflict": q < 0, "reversal": q < -1}

    def test_gradient_norm_identity_and_signs_are_checked(self):
        self.assertTrue(check.gradient_scalar_consistent(self.gradient()))
        changed = self.gradient(); changed["q"] = -.5
        self.assertFalse(check.gradient_scalar_consistent(changed))
        changed = self.gradient(); changed["conflict"] = False
        self.assertFalse(check.gradient_scalar_consistent(changed))
        self.assertTrue(check.gradient_scalar_consistent(self.gradient(-1.2, 2.)))
        self.assertFalse(check.gradient_scalar_consistent(self.gradient(-1.2, .5)))

    def test_zero_and_nonfinite_gradients_are_not_valid_evidence(self):
        zero = {"valid": False, "binary_norm": 0., "weighted_aux_norm": 1.,
            "cosine": None, "q": None, "conflict": None, "reversal": None}
        self.assertTrue(check.gradient_scalar_consistent(zero))
        zero["valid"] = True
        self.assertFalse(check.gradient_scalar_consistent(zero))
        changed = self.gradient(); changed["binary_norm"] = float("nan")
        self.assertFalse(check.gradient_scalar_consistent(changed))

    def groups(self):
        return [{"fold": fold, "stratum": "FP", "diagnosis": "ALL",
            "feature": {"mean_q": -.1, "conflict_fraction": .6}} for fold in (0, 1)]

    def test_gradient_gate_requires_both_folds_mean_and_majority(self):
        self.assertTrue(check.gradient_gate(self.groups()))
        rows = self.groups(); rows[1]["feature"]["mean_q"] = 0
        self.assertFalse(check.gradient_gate(rows))
        rows = self.groups(); rows[1]["feature"]["conflict_fraction"] = .5
        self.assertFalse(check.gradient_gate(rows))
        self.assertFalse(check.gradient_gate(self.groups()[:1]))
        rows = self.groups(); rows[1]["fold"] = 0
        self.assertFalse(check.gradient_gate(rows))

    def test_gradient_group_reconstruction_reports_magnitude(self):
        rows = [{"feature": self.gradient(q)} for q in (-.25, .1, -.4)]
        summary = check.gradient_summary(rows, "feature")
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["valid_count"], 3)
        self.assertAlmostEqual(summary["mean_q"], -.55/3)
        self.assertAlmostEqual(summary["conflict_fraction"], 2/3)
        self.assertEqual(summary["reversal_fraction"], 0.)

    def test_sample_is_score_independent_with_fixed_diagnosis_caps(self):
        lesions = []; images = []
        for i in range(10):
            lesion = f"L{i}"
            lesions.append({"source": "BCN20000", "oof_fold": 0, "diagnosis": "NV", "false_positive": True,
                "lesion_id": lesion, "direct_probability": .7, "audit_threshold": .2})
            for j in range(2):
                image = f"I{i}-{j}"
                images.append({"source": "BCN20000", "image_id": image, "lesion_id": lesion, "split_group_id": lesion,
                    "target": 0, "diagnosis": "NV", "diagnosis_label_available": 1, "sha256": hashlib.sha256(image.encode()).hexdigest(),
                    "image_path": image+".jpg", "oof_fold": 0, "direct_probability": .1+j*.8})
        audit = pd.DataFrame(lesions); photos = pd.DataFrame(images)
        selected, support = check.independent_gradient_sample(audit, photos)
        self.assertEqual(len(selected), 8); self.assertFalse(selected.lesion_id.duplicated().any())
        photos.direct_probability = 1-photos.direct_probability
        changed, changed_support = check.independent_gradient_sample(audit, photos)
        self.assertEqual(selected.image_id.tolist(), changed.image_id.tolist())
        self.assertEqual(support, changed_support)


if __name__ == "__main__":
    unittest.main()
