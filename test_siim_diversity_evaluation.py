"""Synthetic checks for leakage boundaries, strict gates, and paired uncertainty."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import siim_diversity_evaluation as evaluation


def fixture():
    partitions = []
    for role in ("cal", "score"):
        rows = []
        for source in ("A", "B"):
            for index in range(132):
                target = int(index < 32)
                row = {"source": source, "lesion_id": f"{role}-{source}-{index}",
                    "split_group_id": f"{role}-{source}-{index // 2}", "target": target}
                for arm in evaluation.ARMS:
                    false_alarms = {"control": 30, "natural_reference": 20, "siim": 5}[arm]
                    row[arm] = (.5 if target else .1) if role == "cal" else (
                        .8 if target else (.6 if index < 32 + false_alarms else .1))
                rows.append(row)
        partitions.append(pd.DataFrame(rows))
    return partitions


class SiimEvaluationTests(unittest.TestCase):
    def run_evaluation(self, calibration, scoring):
        return evaluation.evaluate_siim_study(calibration, scoring, bootstrap_replicates=25, bootstrap_seed=4)

    def test_success_requires_both_references_and_preserves_decisions(self):
        calibration, scoring = fixture()
        report, decisions = self.run_evaluation(calibration, scoring)
        self.assertTrue(report["pilot_success"])
        self.assertEqual(report["scoring"]["siim"]["metrics"]["false_positives"], 10)
        self.assertEqual(report["thresholds"], dict.fromkeys(evaluation.ARMS, .5))
        self.assertEqual(len(decisions), 3 * len(scoring))
        self.assertFalse(report["independent_confirmation"])
        scoring["natural_reference"] = scoring["siim"]
        tied, _ = self.run_evaluation(calibration, scoring)
        self.assertTrue(tied["comparisons"]["control"]["passed"])
        self.assertFalse(tied["comparisons"]["natural_reference"]["passed"])
        self.assertFalse(tied["pilot_success"])

    def test_scoring_labels_and_probabilities_cannot_change_point_thresholds(self):
        calibration, scoring = fixture()
        original, _ = self.run_evaluation(calibration, scoring)
        changed = scoring.copy()
        changed.loc[0, "target"] = 0
        changed.loc[40, "target"] = 1
        changed[list(evaluation.ARMS)] = 1 - changed[list(evaluation.ARMS)]
        updated, _ = self.run_evaluation(calibration, changed)
        self.assertEqual(original["thresholds"], updated["thresholds"])
        self.assertNotEqual(original["scoring"], updated["scoring"])

    def test_group_or_lesion_crossing_fails_closed(self):
        calibration, scoring = fixture()
        crossing = scoring.copy()
        crossing.loc[0, "split_group_id"] = calibration.loc[0, "split_group_id"]
        with self.assertRaisesRegex(ValueError, "split group"):
            self.run_evaluation(calibration, crossing)
        crossing = scoring.copy()
        crossing.loc[0, "lesion_id"] = calibration.loc[0, "lesion_id"]
        with self.assertRaisesRegex(ValueError, "lesion crosses"):
            self.run_evaluation(calibration, crossing)

    def test_one_extra_source_miss_can_exceed_three_percentage_points(self):
        calibration, scoring = fixture()
        scoring.loc[0, "siim"] = .1
        report, _ = self.run_evaluation(calibration, scoring)
        checks = report["comparisons"]["control"]["by_source"]["A"]["checks"]
        self.assertTrue(checks["extra_false_negatives_at_most_one"])
        self.assertFalse(checks["recall_loss_at_most_3pp"])
        self.assertFalse(report["pilot_success"])

    def test_all_positive_classifier_cannot_pass(self):
        calibration, scoring = fixture()
        calibration["siim"] = .5
        scoring["siim"] = .5
        report, _ = self.run_evaluation(calibration, scoring)
        self.assertEqual(report["scoring"]["siim"]["metrics"]["sensitivity"], 1.)
        self.assertEqual(report["scoring"]["siim"]["metrics"]["specificity"], 0.)
        self.assertFalse(report["pilot_success"])

    def test_bootstrap_refits_thresholds_and_row_order_is_irrelevant(self):
        calibration, scoring = fixture()
        with patch.object(evaluation, "fit_recall_threshold", wraps=evaluation.fit_recall_threshold) as fitted:
            report, _ = self.run_evaluation(calibration, scoring)
        self.assertEqual(fitted.call_count, 3 * (25 + 1))
        shuffled, _ = self.run_evaluation(calibration.sample(frac=1, random_state=5), scoring.sample(frac=1, random_state=7))
        self.assertEqual(report, shuffled)
        self.assertEqual(report["bootstrap"]["comparisons"]["control"]["specificity_change"]["valid_replicates"], 25)

    def test_single_class_source_is_safe_and_does_not_pass_source_gate(self):
        calibration, scoring = fixture()
        calibration = calibration[~(calibration.source.eq("A") & calibration.target.eq(1))]
        scoring = scoring[~(scoring.source.eq("A") & scoring.target.eq(1))]
        report, _ = self.run_evaluation(calibration, scoring)
        self.assertIsNone(report["scoring"]["siim"]["by_source"]["A"]["sensitivity"])
        self.assertFalse(report["comparisons"]["control"]["by_source"]["A"]["passed"])

    def test_invalid_scores_and_duplicate_rows_rejected(self):
        calibration, scoring = fixture()
        invalid = scoring.copy()
        invalid.loc[0, "siim"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_evaluation(calibration, invalid)
        invalid.loc[0, "siim"] = 1.1
        with self.assertRaisesRegex(ValueError, "Invalid"):
            self.run_evaluation(calibration, invalid)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_evaluation(calibration, pd.concat([scoring, scoring.iloc[:1]]))

    def test_repeats_require_exact_seeds_and_positive_each_seed_interval(self):
        calibration, scoring = fixture()
        report, _ = self.run_evaluation(calibration, scoring)
        with self.assertRaisesRegex(ValueError, "exactly"):
            evaluation.summarize_repeats({42: report})
        reports = {seed: copy.deepcopy(report) for seed in evaluation.REPEAT_SEEDS}
        self.assertTrue(evaluation.summarize_repeats(reports)["robust_development_success"])
        reports[137]["bootstrap"]["comparisons"]["control"]["specificity_change"]["lower_95"] = 0.
        self.assertFalse(evaluation.summarize_repeats(reports)["robust_development_success"])


if __name__ == "__main__":
    unittest.main()
