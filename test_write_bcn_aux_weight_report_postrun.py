"""Regression checks against completed, independently verified study evidence."""
from copy import deepcopy
import unittest
import write_bcn_aux_weight_report_postrun as repair


class CompletedEvidenceReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not repair.frozen.DEFAULT_STUDY.is_dir():
            raise unittest.SkipTest("Requires the local auxiliary-weight run and its verification records.")
        cls.bundle = repair.frozen.load_evidence()

    def test_actual_schema_reproduces_original_failure(self):
        self.assertNotIn("limits", self.bundle["gradient"])
        self.assertEqual(len(self.bundle["gradient"]["limitations"]), 5)
        with self.assertRaisesRegex(KeyError, "limits"):
            repair.frozen.render(self.bundle)

    def test_complete_actual_render_preserves_metrics_and_counterevidence(self):
        original = deepcopy(self.bundle)
        adjusted = repair.adapted_bundle(self.bundle)
        text = repair.frozen.render(adjusted)
        self.assertEqual(self.bundle, original)
        self.assertEqual(adjusted["gradient"]["limits"], self.bundle["gradient"]["limitations"])
        for expected in ("[[1492, 804], [8, 165]]", "[[1485, 811], [8, 165]]", "64.68%", "95.38%",
                "No outer bootstrap was run", "The zero-weight proposal was rejected before training",
                "-0.4918", "65.96%", "12.77%", "Increasing auxiliary strength may create new false positives"):
            self.assertIn(expected, text)
        for limitation in original["gradient"]["limitations"]: self.assertIn(limitation, text)
        self.assertNotIn("separately calibrated development scoring", text)
        self.assertNotIn("Frozen thresholds:", text)

    def test_all_frozen_sources_snapshots_and_raw_inputs_remain_unchanged(self):
        repair.verify_frozen_sources(self.bundle)
        self.assertEqual(len(self.bundle["plan"]["code_sha256"]), 82)
        for name, expected in self.bundle["evidence_sha256"].items():
            self.assertEqual(repair.frozen.file_hash(repair.frozen.local_path(name)), expected, name)


class SchemaAdapterTests(unittest.TestCase):
    def test_only_the_observed_missing_key_is_adapted(self):
        bundle = {"gradient": {"limitations": ["inference-mode gradients"]}}
        adjusted = repair.adapted_bundle(bundle)
        self.assertEqual(adjusted["gradient"]["limits"], bundle["gradient"]["limitations"])
        self.assertNotIn("limits", bundle["gradient"])
        for change in ({"limits": []}, {"limitations": None}, {"limitations": [123]}, {"limitations": []}):
            altered = deepcopy(bundle)
            altered["gradient"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                repair.adapted_bundle(altered)


if __name__ == "__main__": unittest.main()
