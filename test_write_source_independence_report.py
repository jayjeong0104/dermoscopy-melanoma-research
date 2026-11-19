"""Guard faithful reporting, frozen decisions and preservation of study evidence."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import write_source_independence_report as writer
from test_write_source_allocation_report import bundle as prior_bundle


def fixture(study):
    data = prior_bundle(study)
    data["audit"]["source_label_association"] = {
        "control": {"source_rows": [{"source": "BCN20000", "negative_draws": 5000,
            "melanoma_draws": 2500, "total_draws": 7500, "p_melanoma_given_source": 1/3}],
            "source_only_roc_auc": .58, "source_only_ap": .29, "mutual_information_bits": .014},
        "candidate": {"source_rows": [{"source": "BCN20000", "negative_draws": 5625,
            "melanoma_draws": 1875, "total_draws": 7500, "p_melanoma_given_source": .25}],
            "source_only_roc_auc": .5, "source_only_ap": .25, "mutual_information_bits": 0.}}
    data["software"] = {"checks": [{"name": "fixture checks", "tests": 1, "passed": True,
                                     "log": str(study / "checks.log")} ]}
    return data


class ReportTests(unittest.TestCase):
    def setUp(self):
        scratch = writer.ROOT / "artifacts/test_scratch"
        scratch.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_failure_all_sources_intervals_candidates_and_stopping_are_visible(self):
        text = writer.render(fixture(self.root))
        for expected in ("did not establish a robust development improvement", "pilot failed",
            "[[70, 30], [0, 10]]", "DERM12345", "HAM10000", "-20.00 to +1.00 pp",
            "false_positives_reduced_at_least_20_percent", "Unattempted conditional seeds: [137, 314]",
            "| 42 | Source independent sampling | finetune | 4 |"):
            self.assertIn(expected, text)

    def test_sampling_signal_does_not_become_causal_or_clinical_claim(self):
        text = writer.render(fixture(self.root))
        for expected in ("not by itself proof", "25% within every source", "one draw",
            "not measured diagnostic performance", "source-specific threshold", "already known",
            "Source identity is not required", "repeatedly inspected development", "no test/HIBA"):
            self.assertIn(expected, text)
        self.assertNotIn("The candidate met the predefined", text)

    def test_reporting_does_not_promote_even_a_repeated_development_success(self):
        data = fixture(self.root)
        data["result"]["decision"] = {"robust_development_success": True}
        data["pairs"][42]["report"]["pilot_success"] = True
        data["result"]["completed_seeds"] = [42, 137, 314]
        data["result"]["unattempted_seeds"] = []
        for seed in (137, 314):
            data["pairs"][seed] = copy.deepcopy(data["pairs"][42])
        text = writer.render(data)
        self.assertIn("met the predefined repeated-seed development criteria", text)
        self.assertIn("No released model was replaced or published", text)
        self.assertIn("do not establish independent clinical performance", text)

    def test_report_provenance_and_existing_outputs_are_preserved(self):
        destination = self.root / "report.md"
        with patch.object(writer, "load_evidence", return_value=fixture(self.root)):
            result = writer.write_report(self.root, destination)
            self.assertFalse(result["publication_or_promotion"])
            self.assertEqual(result["report_sha256"], writer.common.file_hash(destination))
            self.assertEqual(writer.write_report(self.root, destination), result)
            destination.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserved"):
                writer.write_report(self.root, destination)
            self.assertEqual(destination.read_text(), "preserve")

    def test_no_unverified_or_external_report(self):
        with self.assertRaises(FileNotFoundError):
            writer.load_evidence(self.root)
        with self.assertRaisesRegex(ValueError, "inside"):
            writer.write_report(self.root, writer.ROOT.parent / "outside.md")

    def test_changed_bound_record_is_rejected(self):
        target = self.root / "study_result.json"
        target.write_text("{}", encoding="utf-8")
        (self.root / "final_verification.json").write_text(json.dumps({"status": "passed", "issues": [],
            "checked_sha256": {str(target): writer.common.file_hash(target)}}), encoding="utf-8")
        records = writer.common.VerifiedRecords(self.root)
        records.json(target)
        target.write_text('{"changed":true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after verification"):
            records.json(target)


if __name__ == "__main__":
    unittest.main()
