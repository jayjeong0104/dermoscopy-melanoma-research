"""Protect source/class sequences, negatives, group caps and resumable policies."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import controlled_sampling as original
import positive_tail_sampling as sampling
from test_positive_tail_audit import fixture
from positive_tail_audit import derive_positive_group_weights


class PositiveTailSamplingTests(unittest.TestCase):
    def setUp(self):
        self.fit, predictions = fixture()
        self.weights = derive_positive_group_weights(self.fit, predictions)
        self.canonical = sampling.canonical_fitting_frame(self.fit)
        self.source_weights = original.derive_base_source_weights(self.fit)

    def candidate(self, **kwargs):
        return sampling.make_policy(self.fit, self.source_weights, metadata_age_median=55.,
            positive_group_weights=self.weights, **kwargs)

    def test_every_negative_and_source_class_position_is_identical(self):
        for seed in (42, 137, 314):
            base = original.make_policy(self.fit, self.source_weights, seed=seed, metadata_age_median=55.)
            candidate = self.candidate(seed=seed)
            self.assertEqual(candidate["base_policy_content_sha256"], base["content_sha256"])
            for stage in ("head", "finetune"):
                old = np.asarray(base["stages"][stage]["draw_indices"])
                new = np.asarray(candidate["stages"][stage]["draw_indices"])
                old_rows, new_rows = self.canonical.iloc[old], self.canonical.iloc[new]
                np.testing.assert_array_equal(old_rows.source, new_rows.source)
                np.testing.assert_array_equal(old_rows.target, new_rows.target)
                negatives = old_rows.target.to_numpy() == 0
                np.testing.assert_array_equal(old[negatives], new[negatives])
                self.assertTrue(np.any(old[~negatives] != new[~negatives]))
                self.assertEqual(int((~negatives).sum()), len(old)//4)

    def test_all_one_weights_reproduce_entire_original_draw_schedule(self):
        all_one = self.weights.assign(group_weight=1, weight=1)
        for seed in (42, 137, 314):
            base = original.make_policy(self.fit, self.source_weights, seed=seed, metadata_age_median=55.)
            null = sampling.make_policy(self.fit, self.source_weights, seed=seed, metadata_age_median=55.,
                positive_group_weights=all_one)
            for stage in ("head", "finetune"):
                self.assertEqual(base["stages"][stage]["draw_indices"], null["stages"][stage]["draw_indices"])

    def test_expected_group_caps_and_uniform_lesion_photo_conditionals(self):
        before = original.expected_probabilities(self.canonical, self.source_weights)
        after = sampling.expected_probabilities(self.canonical, self.source_weights, self.weights)
        negative = self.canonical.target.eq(0)
        np.testing.assert_array_equal(before[negative], after[negative])
        self.assertAlmostEqual(after[self.canonical.target.eq(1)].sum(), .25)
        working = self.canonical.assign(before=before, after=after, ratio=after/before)
        for _, group in working.loc[~negative].groupby(["source", "split_group_id"]):
            self.assertLessEqual(group.ratio.max(), 2.)
            np.testing.assert_allclose(group.ratio, group.ratio.iloc[0], rtol=0, atol=1e-12)
            masses = group.groupby("lesion_id").after.sum().to_numpy()
            np.testing.assert_allclose(masses, masses[0])
            for _, lesion in group.groupby("lesion_id"):
                np.testing.assert_allclose(lesion.after, lesion.after.iloc[0])

    def test_group_patient_bijection_and_exact_weight_coverage_are_required(self):
        changed = self.fit.copy()
        patient = changed.loc[changed.target.eq(1), "patient_id"].iloc[0]
        second = changed.loc[changed.target.eq(1)&changed.patient_id.eq(patient), "lesion_id"].unique()[1]
        changed.loc[changed.lesion_id.eq(second), "patient_id"] = "another_patient"
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            sampling.make_policy(changed, self.source_weights, metadata_age_median=55., positive_group_weights=self.weights)
        for weights in (self.weights.iloc[:-1], self.weights.assign(group_weight=3),
                self.weights.assign(weight=2), self.weights.assign(split_group_id="missing"),
                self.weights.assign(group_weight=2, weight=2)):
            with self.assertRaises(ValueError):
                sampling.make_policy(self.fit, self.source_weights, metadata_age_median=55., positive_group_weights=weights)

    def test_unapproved_distribution_budget_or_roles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "fixed"):
            self.candidate(fine_tune_epochs=12)
        weights = copy.deepcopy(self.source_weights)
        weights["1"] = {"A": .6, "B": .4}
        with self.assertRaisesRegex(ValueError, "original control source"):
            sampling.make_policy(self.fit, weights, metadata_age_median=55., positive_group_weights=self.weights)
        changed = self.fit.assign(study_role="calibration")
        with self.assertRaisesRegex(ValueError, "fitting rows"):
            sampling.make_policy(changed, self.source_weights, metadata_age_median=55., positive_group_weights=self.weights)

    def test_policy_reload_row_alignment_resume_and_tampering(self):
        policy = self.candidate()
        with TemporaryDirectory() as temp:
            path = Path(temp)/"policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            shuffled = self.fit.sample(frac=1, random_state=5).reset_index(drop=True)
            loaded, aligned = sampling.load_policy(path, shuffled)
            self.assertEqual(loaded, policy)
            for stage, spec in policy["stages"].items():
                np.testing.assert_array_equal(shuffled.iloc[aligned[stage]].image_id,
                    self.canonical.iloc[spec["draw_indices"]].image_id)
                rest = sampling.remaining_draws(policy, aligned, stage, 1)
                np.testing.assert_array_equal(rest, aligned[stage][4000:])
            bad = copy.deepcopy(policy)
            bad["stages"]["head"]["draw_indices"][0] = (bad["stages"]["head"]["draw_indices"][0]+1)%len(self.fit)
            bad["content_sha256"] = original.digest({k: v for k, v in bad.items() if k != "content_sha256"})
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "deterministic recomputation"):
                sampling.load_policy(path, shuffled)

    def test_v1_delegation_and_existing_budget_exposure_apis(self):
        base = original.make_policy(self.fit, self.source_weights, metadata_age_median=55.)
        self.assertEqual(base, sampling.make_policy(self.fit, self.source_weights, metadata_age_median=55.))
        with TemporaryDirectory() as temp:
            path = Path(temp)/"v1.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            self.assertEqual(sampling.load_policy(path, self.fit)[0], base)
        policy = self.candidate()
        self.assertEqual(sampling.exposure_report(self.fit, policy)["draws"], 24000)
        self.assertEqual(sampling.stage_budget_evidence(policy, "finetune", 4000, 999, 4)["optimizer_update_shortfall"], 1)


if __name__ == "__main__":
    unittest.main()
