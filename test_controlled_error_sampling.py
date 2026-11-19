"""CPU checks for isolated capped sampling and unchanged legacy training paths."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import controlled_sampling as base
import controlled_error_sampling as sampling


def fixture():
    rows = []
    for source in ("A", "B"):
        for target, count in ((0, 12), (1, 3)):
            for number in range(count):
                lesion = f"{source}_{target}_{number}"
                patient = f"p{target}_{number // 3}" if source == "A" else None
                for photo in range(3 if number == 0 else 1):
                    rows.append({"source": source, "image_id": f"{lesion}_{photo}",
                        "sha256": f"sha_{lesion}_{photo}", "image_path": f"{lesion}_{photo}.jpg",
                        "lesion_id": lesion, "split_group_id": f"{source}::{patient or lesion}",
                        "patient_id": patient, "target": target,
                        "diagnosis": "MEL" if target else "NV" if number < 8 else "BKL",
                        "diagnosis_label_available": 1, "width": 600, "height": 450})
    return pd.DataFrame(rows)


def weights_for(frame):
    result = frame.drop_duplicates(["source", "lesion_id"])[
        ["source", "lesion_id", "split_group_id", "target"]].copy()
    result["weight"] = np.where(result.lesion_id.isin(["A_0_0", "B_0_0"]), 2, 1)
    return result


def policy_for(frame, weights=None, **changes):
    args = dict(seed=42, head_epochs=2, fine_tune_epochs=4, steps_per_epoch=24,
        batch_size=4, metadata_age_median=55., weights_sha256="a" * 64)
    args.update(changes)
    return sampling.make_error_policy(frame, base.derive_base_source_weights(frame),
        weights_for(frame) if weights is None else weights, **args)


class ControlledErrorSamplingTests(unittest.TestCase):
    def test_exact_class_source_quotas_and_positive_draws_preserved(self):
        frame = fixture()
        original = base.make_policy(frame, base.derive_base_source_weights(frame),
            seed=42, head_epochs=2, fine_tune_epochs=4, steps_per_epoch=24,
            batch_size=4, metadata_age_median=55.)
        candidate = policy_for(frame)
        canonical = base.canonical_frame(frame)
        for stage in ("head", "finetune"):
            before = canonical.iloc[original["stages"][stage]["draw_indices"]].reset_index(drop=True)
            after = canonical.iloc[candidate["stages"][stage]["draw_indices"]].reset_index(drop=True)
            pd.testing.assert_series_equal(before.groupby(["source", "target"]).size(),
                after.groupby(["source", "target"]).size())
            np.testing.assert_array_equal(before.target, after.target)
            pd.testing.assert_frame_equal(before.loc[before.target.eq(1)], after.loc[after.target.eq(1)])
            self.assertFalse(before.loc[before.target.eq(0)].image_id.equals(after.loc[after.target.eq(0)].image_id))

    def test_expected_source_mass_patient_lesion_caps_and_photo_uniformity(self):
        frame = fixture()
        policy = policy_for(frame)
        canonical = base.canonical_frame(frame)
        original = base.expected_probabilities(canonical, policy["source_probabilities_given_class"])
        weighted = np.asarray([row["expected_probability"] for row in policy["images"]])
        rows = canonical.assign(original=original, weighted=weighted)
        np.testing.assert_array_equal(rows.loc[rows.target.eq(1), "original"], rows.loc[rows.target.eq(1), "weighted"])
        for _, group in rows.groupby(["source", "target"]):
            self.assertAlmostEqual(group.original.sum(), group.weighted.sum())
        for key in (["patient_unit"], ["source", "lesion_id"]):
            masses = rows.groupby(key)[["original", "weighted"]].sum()
            ratio = masses.weighted / masses.original
            self.assertTrue(ratio.between(.5, 2.).all())
        for _, group in rows.groupby(["source", "lesion_id"]):
            self.assertEqual(group.weighted.nunique(), 1)
        report = sampling.exposure_report(frame, policy)
        self.assertEqual(report["negative_weighting"]["boosted_lesions"], 2)
        self.assertLessEqual(report["negative_weighting"]["expected_exposure_bounds"]["patient"]["maximum_relative_probability"], 2.)

    def test_lesion_and_patient_sizes_do_not_multiply_boost(self):
        frame = fixture()
        policy = policy_for(frame)
        canonical = base.canonical_frame(frame)
        probability = np.asarray([row["expected_probability"] for row in policy["images"]])
        rows = canonical.assign(probability=probability)
        # A's lesions0,1,2 share a patient, but photo count is 3 for lesion0.
        first = rows.loc[rows.lesion_id.eq("A_0_0"), "probability"].sum()
        second = rows.loc[rows.lesion_id.eq("A_0_1"), "probability"].sum()
        self.assertAlmostEqual(first, 2 * second)

    def test_bad_weights_missing_id_labels_and_groups_rejected(self):
        frame = fixture()
        weights = weights_for(frame)
        bads = [weights.iloc[:-1], pd.concat([weights, weights.iloc[:1]])]
        for name, value in (("target", 1), ("split_group_id", "wrong"), ("weight", 3), ("weight", np.nan)):
            bad = weights.copy(); bad.loc[bad.index[0], name] = value; bads.append(bad)
        bad = weights.copy(); bad.loc[bad.target.eq(1), "weight"] = 2; bads.append(bad)
        bad = weights.copy(); bad.loc[bad.target.eq(0) & bad.source.eq("A"), "weight"] = 2; bads.append(bad)
        for bad in bads:
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                policy_for(frame, bad)

    def test_unknown_other_cancers_and_nonpredeclared_diagnoses_rejected(self):
        for diagnosis, available in (("BCC", 1), ("UNKNOWN", 0), ("DF", 1)):
            frame = fixture()
            frame.loc[frame.lesion_id.eq("A_0_0"), ["diagnosis", "diagnosis_label_available"]] = [diagnosis, available]
            with self.subTest(diagnosis=diagnosis), self.assertRaises(ValueError):
                policy_for(frame)
        with self.assertRaises(ValueError): policy_for(fixture(), allowed_diagnoses=("BCC",))
        with self.assertRaises(ValueError): policy_for(fixture(), weights_sha256="unbound")

    def test_row_order_invariance_and_resume_identity(self):
        frame = fixture()
        policy = policy_for(frame)
        shuffled = frame.sample(frac=1, random_state=137).reset_index(drop=True)
        self.assertEqual(policy, policy_for(shuffled, weights_for(frame).sample(frac=1, random_state=8)))
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "policy.json"; path.write_text(json.dumps(policy))
            loaded, draws = sampling.load_policy(path, shuffled)
            canonical = base.canonical_frame(frame)
            for stage, spec in loaded["stages"].items():
                np.testing.assert_array_equal(shuffled.iloc[draws[stage]].image_id,
                    canonical.iloc[spec["draw_indices"]].image_id)
                np.testing.assert_array_equal(sampling.remaining_draws(loaded, draws, stage, 1), draws[stage][96:])

    def test_rehashed_modified_probabilities_draws_or_cap_rejected(self):
        frame = fixture()
        original = policy_for(frame)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "policy.json"
            for kind in ("probability", "draw", "weight", "cap"):
                policy = copy.deepcopy(original)
                if kind == "probability": policy["images"][0]["expected_probability"] += .01
                if kind == "draw": policy["stages"]["head"]["draw_indices"][0] = 0
                if kind == "weight": policy["negative_weights"]["records"][0]["weight"] = 1
                if kind == "cap": policy["negative_weights"]["maximum_selected_fraction_per_source"] = .5
                policy["content_sha256"] = base.digest({key: value for key, value in policy.items() if key != "content_sha256"})
                path.write_text(json.dumps(policy))
                with self.subTest(kind=kind), self.assertRaises(ValueError): sampling.load_policy(path, frame)

    def test_legacy_load_and_reports_unchanged(self):
        frame = fixture()
        policy = base.make_policy(frame, base.derive_base_source_weights(frame), metadata_age_median=55.)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "policy.json"; path.write_text(json.dumps(policy))
            original, expected = base.load_policy(path, frame)
            actual, draws = sampling.load_policy(path, frame)
            self.assertEqual(original, actual)
            for stage in expected: np.testing.assert_array_equal(expected[stage], draws[stage])
        self.assertEqual(base.exposure_report(frame, policy), sampling.exposure_report(frame, policy))
        self.assertIs(sampling.initial_model_fingerprint, base.initial_model_fingerprint)
        self.assertIs(sampling.stage_budget_evidence, base.stage_budget_evidence)

    def test_wrapper_injects_and_restores_only_sampling_module(self):
        import train_error_study
        observed = []
        def fake_main(): observed.append(sys.modules["controlled_sampling"])
        fake = types.SimpleNamespace(main=fake_main)
        with patch.dict(sys.modules, {"train_multitask": fake}): train_error_study.main()
        self.assertEqual(observed, [sampling])
        self.assertIs(sys.modules["controlled_sampling"], base)
        fake.main = lambda: (_ for _ in ()).throw(RuntimeError("failure"))
        with patch.dict(sys.modules, {"train_multitask": fake}), self.assertRaises(RuntimeError): train_error_study.main()
        self.assertIs(sys.modules["controlled_sampling"], base)


if __name__ == "__main__":
    unittest.main()
