"""Render synthetic evidence in memory; never write fake study results."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from siim_diversity_evaluation import evaluate_siim_study
from test_siim_diversity_evaluation import fixture
import write_siim_diversity_report as writer


def bundle():
    calibration, scoring = fixture()
    # A deliberate synthetic failure exercises honest reporting of rejection.
    scoring["siim"] = .5
    calibration["siim"] = .5
    report, _ = evaluate_siim_study(calibration, scoring, bootstrap_replicates=5)
    metrics = report["scoring"]["control"]["metrics"]
    stage = lambda name, count: {"stage": name, "epoch_one_based": 1, "score": .7, "sha256": name * 8}
    selected = stage("head", 2)
    exposure = {"draws": 24000, "class_source": [{"source": "Synthetic", "target": 0, "draws": 18000},
        {"source": "Synthetic", "target": 1, "draws": 6000}],
        "patient_units": {"visited": 100, "units": 110, "effective_units_expected": 75.5, "maximum_unit_draws": 200},
        "lesion_units": {"visited": 150, "units": 170}, "missing_patient_images": 50}
    arm = {"selection": {"selected": selected, "candidates": [selected, stage("finetune", 4)]},
        "run": Path("synthetic/run"), "config": {}, "exposure": exposure,
        "budgets": {name: {"epochs": count, "microbatches": count * 1000, "optimizer_updates": count * 250,
            "optimizer_update_shortfall": 0} for name, count in (("head", 2), ("finetune", 4))},
        "attempts": {phase: [{"started_at": "synthetic-start", "finished_at": "synthetic-finish",
            "elapsed_seconds": 120., "status": "complete"}] for phase in ("training", "calibration", "scoring")}}
    counts = [{"study_role": role, "source": "DERM12345", "manifest_lesion_ids": 100,
        "melanoma_ids": positives, "split_groups": 20, "known_patients": 20, "known_melanoma_patients": patients}
        for role, positives, patients in (("calibration", 31, 8), ("scored", 32, 7))]
    return {"study": Path("synthetic/study"), "completion": {"completed_at": "synthetic-time"},
        "plan": {"budget_per_run": {"image_draws": 24000, "head_epochs": 2, "fine_epochs": 4},
                 "runtime": {"packages": {"tensorflow": "synthetic"}}},
        "result": {"decision": {"accepted": False}, "completed_seeds": [42], "unattempted_seeds": [137, 314]},
        "baseline": {"checkpoint_sha256": "baseline-hash"}, "baseline_microbatches": 77312,
        "data_completion": {"image_verification": {"images_verified": 52021, "bytes_verified": 33786732758}},
        "software": {"native_full_suite": {"tests": 302, "passed": True, "note": "Synthetic chronology note."},
            "wsl_final_focused_suite": {"tests": 33, "passed": True}},
        "prior": {"results": {name: {"metrics": metrics} for name in ("natural_saved", "corrected_clean_b1",
            "corrected_clean_b1_plus_panderm", "equal_checkpoint_ensemble")}},
        "pairs": {42: {"report": report, "arms": {"control": copy.deepcopy(arm), "siim": copy.deepcopy(arm)}}},
        "data": {"partition_counts": counts, "eligible_siim_images": 100, "siim_melanoma_images": 10,
            "siim_known_positive_patients": 8, "cached_exact_duplicate_groups": 433,
            "existing_exact_duplicate_exclusions": 433, "sha256_overlap_entire_base": 0,
            "image_id_overlap_entire_base": 0, "siim_resolution_distribution": [{"width": 600, "height": 400,
                "images": 100, "melanomas": 10}]}}


def link(label, path):
    return f"[{label}]({Path(path).as_posix()})"


class StudyReportTests(unittest.TestCase):
    def test_incomplete_study_rejected_before_any_report_write(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary)
            with self.assertRaisesRegex(ValueError, "completed study"):
                writer.write_report(path, path / "synthetic.md")
            self.assertFalse((path / "synthetic.md").exists())

    def test_rejection_tables_intervals_and_exposure_are_rendered(self):
        text = writer.render_report(bundle(), link)
        self.assertIn("pilot did not pass", text)
        self.assertIn("conditional repeat seeds were not run", text)
        self.assertIn("false positives reduced at least 20 percent", text)
        self.assertIn("Confusion matrices are [[TN, FP], [FN, TP]]", text)
        self.assertIn("77,312 microbatches", text)
        self.assertIn("| Synthetic | 18000 | 6000 |", text)
        self.assertIn("433 byte-identical groups", text)
        self.assertIn("Specificity change 95% CI", text)
        self.assertIn("7 known patients; calibration has 31 IDs from 8 patients", text)
        self.assertIn("scoring/inference_complete.json", text)
        self.assertNotIn("independent clinical confirmation", text)
        self.assertIn("## Remaining bottleneck", text)
        self.assertIn("Despite meeting the scored sensitivity target", text)
        self.assertIn("does not separate ranking limitations", text)
        self.assertIn("all 52,021 fitting/model-selection image files", text)
        self.assertIn("302 tests in the native full suite", text)
        self.assertIn("33 tests in the final WSL focused suite", text)
        self.assertIn("preparation_tests.log", text)

    def test_patient_denominators_come_from_records(self):
        records = bundle()
        records["data"]["partition_counts"][1]["known_melanoma_patients"] = 5
        text = writer.render_report(records, link)
        self.assertIn("32 scored melanoma IDs come from 5 known patients", text)
        self.assertNotIn("seven known patients", text)

    def test_repeat_failure_and_unknown_runtime_are_not_hidden(self):
        records = bundle()
        records["pairs"][42]["report"]["pilot_success"] = True
        records["result"] = {"decision": {"robust_development_success": False, "comparisons": {
            "control": {"checks": {"every_seed_bootstrap_specificity_lower_bound_positive": False},
                "passed": False, "mean_paired_false_positive_reduction": .25}}},
            "completed_seeds": [42, 137, 314], "unattempted_seeds": []}
        records["pairs"][137] = copy.deepcopy(records["pairs"][42])
        records["pairs"][314] = copy.deepcopy(records["pairs"][42])
        records["pairs"][137]["arms"]["control"]["attempts"]["training"][0].pop("elapsed_seconds")
        text = writer.render_report(records, link)
        self.assertIn("repeated comparisons did not establish", text)
        for seed in (42, 137, 314):
            self.assertIn(f"### Seed {seed}", text)
        self.assertIn("| unknown | complete |", text)
        self.assertIn("Unattempted conditional seeds: none", text)
        self.assertIn("Failed repeat checks", text)
        self.assertIn("every seed bootstrap specificity lower bound positive", text)

    def test_rendering_does_not_mutate_evidence(self):
        records = bundle()
        before = copy.deepcopy(records)
        first = writer.render_report(records, link)
        self.assertEqual(records, before)
        self.assertEqual(first, writer.render_report(records, link))

    def test_bottleneck_distinguishes_sensitivity_shortfall_and_budget_boundary(self):
        records = bundle()
        pair = records["pairs"][42]
        metrics = pair["report"]["scoring"]["siim"]["metrics"]
        metrics.update(sensitivity=59 / 64, false_negatives=5, true_positives=59)
        source = pair["report"]["scoring"]["siim"]["by_source"]["A"]
        source.update(sensitivity=27 / 32, false_negatives=5, true_positives=27)
        details = pair["arms"]["siim"]
        details["selection"]["candidates"][1]["epoch_one_based"] = 4
        details["selection"]["selected"] = details["selection"]["candidates"][1]
        text = "\n".join(writer.remaining_bottleneck(records))
        self.assertIn("100.00% calibration sensitivity but 92.19% scored sensitivity", text)
        self.assertIn("A 5/32 melanoma IDs", text)
        self.assertIn("selected finetune epoch 4", text)
        self.assertIn("4/4, the last planned epoch", text)
        self.assertIn("not evidence that more training would improve", text)
        self.assertNotIn("Despite meeting the scored sensitivity target", text)


if __name__ == "__main__":
    unittest.main()
